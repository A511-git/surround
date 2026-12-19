# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Video generation conditioned on input images and a rendered point cloud.

The point cloud is rendered along the target clip's camera path in the target's own projection
and reaches every generated token as that token's render features (``features``). No camera
poses or Plucker rays are involved. ``point_cloud_adapter`` encodes the features, and Cosmos's
per-token ``generation_modulation`` turns them into a scale and shift of the token's generator
states in every decoder layer. The modulation is zero at initialization, so training starts from
the unchanged base model. With ``circular_erp``, an equirectangular target and its render are
encoded, and generated targets decoded, with the seam wrapped (``erp_circular_vae``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import accumulate
from typing import Any, TYPE_CHECKING

import torch
from cosmos_framework.configs.base.defaults.model_config import OmniMoTModelConfig
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import (
    Cosmos3VFMNetwork,
    Cosmos3VFMNetworkConfig,
)
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
from torch import nn
from surround.flow_schedule import (
    install_train_time_schedule,
    validate_train_time_schedule,
)
from surround.point_cloud_conditioning.erp_circular_vae import (
    decode_circular,
    encode_circular,
)
from surround.inference.residency import (
    StageResidency,
    apply_compute_precision,
    inference_residency,
    release_pixel_frames,
)
from surround.point_cloud_conditioning.features import (
    point_cloud_token_features,
    render_feature_dim,
)

if TYPE_CHECKING:
    from cosmos_framework.data.generator.sequence_packing import (
        PackedSequence,
        SequencePlan,
    )
    from cosmos_framework.model.generator.utils.data_and_condition import (
        GenerationDataClean,
    )

# Width of the encoded render feature, and of the noisy-token timestep added beside it.
POINT_CLOUD_ADAPTER_DIM = 256


def place_last_vision_items(
    packed: PackedSequence, items_per_sample: Sequence[int], start: int
) -> None:
    """Start each sample's last vision item ``start`` temporal positions after its first.

    This way the generated target keeps one temporal position
    whatever the number of input images before it. Cosmos packs a sample's vision items back to back,
    so everything from the last item to the end of the sample moves by one offset: the item's
    temporal positions, and every axis of the tokens after it (the end-of-generation token sits
    at one position on all three). Each input image takes one temporal position, so ``start`` must be
    at least the number of input images in the sample.
    """
    if packed.vision is None:
        raise ValueError("target_rope_start needs vision items")
    # Cosmos packs each vision frame as one span; payload_index numbers the items in packing order.
    item_starts: dict[int, int] = {}
    item_ends: dict[int, int] = {}
    for span in packed.vision.spans:
        item_starts.setdefault(span.payload_index, span.sequence_start)
        item_ends[span.payload_index] = span.sequence_start + span.sequence_len
    if len(item_starts) != sum(items_per_sample):
        raise ValueError(
            f"packed {len(item_starts)} vision items, expected {sum(items_per_sample)}"
        )
    positions = packed.position_ids  # [3,L]
    sample_ends = list(accumulate(packed.sample_lens))
    item = 0
    for sample, count in enumerate(items_per_sample):
        if count < 1:
            raise ValueError("target_rope_start needs a vision item in every sample")
        first_item, last_item = item, item + count - 1
        item += count
        first, last = item_starts[first_item], item_starts[last_item]
        origin = positions[0, first].clone()
        if last > first:
            # The earlier items fill the packed sequence between the first and the last.
            extent = float(positions[0, first:last].max() - origin) + 1
            if extent > start:
                raise ValueError(
                    f"target_rope_start={start} overlaps the {count - 1} earlier vision "
                    f"items, which span {extent:g} temporal positions"
                )
        offset = origin + start - positions[0, last]
        target_end = item_ends[last_item]
        positions[0, last:target_end] += offset
        positions[:, target_end : sample_ends[sample]] += offset


def _init_linear(layer: nn.Linear) -> None:
    std = 1.0 / math.sqrt(layer.in_features)
    nn.init.trunc_normal_(layer.weight, std=std, a=-3 * std, b=3 * std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class PointCloudAdapter(nn.Module):
    """Encode each token's render features; project noisy tokens' timesteps alongside."""

    def __init__(self, feature_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.feature_projection = nn.Linear(feature_dim, POINT_CLOUD_ADAPTER_DIM)
        self.timestep_projection = nn.Linear(
            hidden_size, POINT_CLOUD_ADAPTER_DIM, bias=False
        )

    def init_weights(self) -> None:
        _init_linear(self.feature_projection)
        # A forked random stream keeps every later random draw of training unchanged.
        device = self.timestep_projection.weight.device
        with torch.random.fork_rng(
            devices=[device.index] if device.type == "cuda" else []
        ):
            _init_linear(self.timestep_projection)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(self.feature_projection(features))


class PointCloudCosmos3VFMNetwork(Cosmos3VFMNetwork):
    """Cosmos network whose generated tokens are modulated by point-cloud render features."""

    def __init__(
        self,
        language_model: nn.Module,
        config: Cosmos3VFMNetworkConfig,
        *,
        feature_dim: int,
    ) -> None:
        if not config.vision_gen:
            raise ValueError("point-cloud conditioning requires vision generation")
        super().__init__(language_model=language_model, config=config)
        self.point_cloud_adapter = PointCloudAdapter(feature_dim, self.hidden_size)
        # Each token's condition is [render | timestep].
        self.enable_generation_token_conditioning(2 * POINT_CLOUD_ADAPTER_DIM)

    def get_vision_token_conditioner(self) -> nn.Module:
        return self.point_cloud_adapter

    def _encode_vision(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,
        target_dtype: torch.dtype,
        packed_generation_condition: torch.Tensor | None = None,
    ) -> list[tuple[int, int, int]] | None:
        assert packed_generation_condition is not None
        # Autograd rejects sequential indexed writes through sibling views, so both halves are
        # built separately and copied once.
        render_condition = packed_generation_condition.new_zeros(
            (packed_generation_condition.shape[0], POINT_CLOUD_ADAPTER_DIM)
        )
        shapes = super()._encode_vision(
            packed_seq, packed_sequence, target_dtype, render_condition
        )
        timestep_condition = torch.zeros_like(render_condition)
        vision = packed_seq.vision
        if vision is not None and vision.mse_loss_indexes.numel():
            with torch.autocast("cuda", enabled=True, dtype=torch.float32):
                timestep_embedding = self.time_embedder(
                    vision.timesteps.to(torch.float32) * self.timestep_scale
                )
            timestep_condition = timestep_condition.index_copy(
                0,
                vision.mse_loss_indexes,
                self.point_cloud_adapter.timestep_projection(
                    timestep_embedding.to(target_dtype)
                ),
            )
        packed_generation_condition.copy_(
            torch.cat((render_condition, timestep_condition), dim=1)
        )
        return shapes

    def init_weights(self, buffer_device: torch.device | None) -> None:
        super().init_weights(buffer_device)
        self.point_cloud_adapter.init_weights()
        self.reset_generation_token_conditioning()


class PointCloudOmniMoTModel(OmniMoTModel):
    """Generate a clip from input images and a point-cloud render of the clip's camera path."""

    def __init__(
        self,
        config: OmniMoTModelConfig,
        *,
        train_time_distribution: str | None = None,
        train_time_weight: str | None = None,
        circular_erp: bool = False,
        target_rope_start: int | None = None,
    ) -> None:
        validate_train_time_schedule(train_time_distribution, train_time_weight)
        # Vision noise levels and loss weight replacing Cosmos's (flow_schedule); None keeps
        # the config's. Cosmos sets up its flows inside its constructor, so these come first.
        self._train_time_distribution = train_time_distribution
        self._train_time_weight = train_time_weight
        # Wrap the seam of each sample's equirectangular target and render in the VAE
        # (erp_circular_vae); input images keep the plain VAE.
        self._circular_erp = circular_erp
        # The target's temporal RoPE offset from the first input image;
        # None keeps the input images and the target consecutive.
        self._target_rope_start = target_rope_start
        # Cosmos builds the network inside its constructor; the patch size is recorded there.
        self._patch_size: int | None = None
        self._stage_residency: StageResidency | None = None
        # One dtype for the whole run, chosen before Cosmos reads config.precision.
        apply_compute_precision(config)
        super().__init__(config)

    def set_up_scheduler_and_sampler(self) -> None:
        super().set_up_scheduler_and_sampler()
        install_train_time_schedule(
            (self.rectified_flow_image, self.rectified_flow_video),
            distribution=self._train_time_distribution,
            weight=self._train_time_weight,
            shift=self.config.rectified_flow_training_config.shift,
        )

    def build_network(
        self,
        *,
        language_model: nn.Module,
        network_config: Cosmos3VFMNetworkConfig,
    ) -> PointCloudCosmos3VFMNetwork:
        self._patch_size = network_config.latent_patch_size
        return PointCloudCosmos3VFMNetwork(
            language_model=language_model,
            config=network_config,
            feature_dim=render_feature_dim(
                network_config.latent_channel_size, network_config.latent_patch_size
            ),
        )

    def _stage(self) -> StageResidency | None:
        """Inference-only. Training leaves every weight where Cosmos put it."""
        if not inference_residency(self):
            return None
        if self._stage_residency is None:
            self._stage_residency = StageResidency(self)
            self._stage_residency.prepare()
            ema = getattr(self, "net_ema", None)
            if isinstance(ema, nn.Module):
                ema.to(device="cpu")
        return self._stage_residency

    def get_data_and_condition(
        self,
        data_batch: dict[str, Any],
        iteration: int = 1,
        vision_condition_indexes: list[list[int]] | None = None,
    ) -> GenerationDataClean:
        stage = self._stage()
        if stage is None:
            return super().get_data_and_condition(
                data_batch, iteration, vision_condition_indexes
            )
        # Encode uses the VAE. The generator stays on CPU until denoising.
        stage.prepare()
        stage.layers_to_cpu()
        stage.vae_to(stage.device)
        result = super().get_data_and_condition(
            data_batch, iteration, vision_condition_indexes
        )
        stage.vae_to("cpu")
        release_pixel_frames(self, result, data_batch)
        return result

    def build_vision_patch_features(
        self,
        *,
        data_batch: Mapping[str, Any],
        x0_tokens_vision: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
    ) -> list[torch.Tensor] | None:
        assert self._patch_size is not None
        return point_cloud_token_features(
            data_batch=data_batch,
            x0_tokens_vision=x0_tokens_vision,
            num_vision_items_per_sample=num_vision_items_per_sample,
            encode=self._encode_target,
            patch_size=self._patch_size,
            tensor_kwargs=self.tensor_kwargs_fp32,
        )

    def _encode_target(self, video: torch.Tensor) -> torch.Tensor:
        """Encode a target-canvas clip (the target or its render), circularly when enabled."""
        if not self._circular_erp:
            return self.encode(video)
        _require_equirectangular(video, "circular encoding")
        return encode_circular(
            self.encode, video, self.tokenizer_vision_gen.spatial_compression_factor
        )

    def _encode_vision_x0_tokens(
        self,
        raw_state_vision: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
        vision_condition_indexes: list[list[int]] | None,
    ) -> list[torch.Tensor]:
        """Encode every sample's last vision item, its target, circularly when enabled."""
        if not self._circular_erp:
            return super()._encode_vision_x0_tokens(
                raw_state_vision, num_vision_items_per_sample, vision_condition_indexes
            )
        counts = (
            [1] * len(raw_state_vision)
            if num_vision_items_per_sample is None
            else num_vision_items_per_sample
        )
        targets = {end - 1 for end in accumulate(counts)}
        return [
            (self._encode_target if index in targets else self.encode)(state)
            .contiguous()
            .float()
            for index, state in enumerate(raw_state_vision)
        ]

    def _pack_input_sequence(
        self,
        sequence_plans: list[SequencePlan],
        input_text_indexes: list[list[int]],
        gen_data_clean: GenerationDataClean,
        input_timesteps: torch.Tensor,
        include_end_of_generation_token: bool = False,
        skip_text_tokens: bool = False,
        initial_mrope_temporal_offset: int | float = 0,
    ) -> PackedSequence:
        """Place the target at its fixed temporal start, in training and sampling alike."""
        packed = super()._pack_input_sequence(
            sequence_plans,
            input_text_indexes,
            gen_data_clean,
            input_timesteps,
            include_end_of_generation_token=include_end_of_generation_token,
            skip_text_tokens=skip_text_tokens,
            initial_mrope_temporal_offset=initial_mrope_temporal_offset,
        )
        if self._target_rope_start is not None:
            counts = gen_data_clean.num_vision_items_per_sample
            if counts is None:
                raise ValueError(
                    "target_rope_start needs per-sample vision item counts"
                )
            place_last_vision_items(packed, counts, self._target_rope_start)
        return packed

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        stage = self._stage()
        if stage is not None:
            stage.prepare()
            stage.layers_to_cpu()
            stage.vae_to(stage.device)
            latent = stage.cast_latent(latent)
        if not self._circular_erp:
            decoded = super().decode(latent)
        else:
            _require_equirectangular(latent, "circular decoding")
            decoded = decode_circular(
                super().decode, latent, self.tokenizer_vision_gen.spatial_compression_factor
            )
        if stage is not None:
            stage.vae_to("cpu")
        return decoded


def _require_equirectangular(x: torch.Tensor, use: str) -> None:
    """Only an equirectangular canvas, twice as wide as high, has a seam to wrap."""
    if x.shape[-1] != 2 * x.shape[-2]:
        raise ValueError(
            f"{use} expects a 2:1 equirectangular canvas, got {tuple(x.shape)}"
        )
