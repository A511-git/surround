# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Keep inference weights off the GPU except for the stage that is running.

Denoising holds ``cached_layers`` decoder layers. A finished layer returns to
CPU and the layer ``cached_layers`` ahead is copied into that slot, including
across the boundary into the next sampling step. The Wan VAE, the Qwen vision
encoder, the output head and the prompt embedding are on the GPU only while
their own work is running. Every weight uses one compute dtype, chosen once.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

# Released Surround checkpoints have this many decoder layers.
DECODER_LAYER_COUNT = 36
DEFAULT_CACHED_LAYERS = 10
CONFIG_ENV_VAR = "SURROUND_LAYER_WINDOW_CONFIG"
BENCHMARK_CONFIG_VERSION = 1

_cached_layers = DEFAULT_CACHED_LAYERS


def set_cached_layers(count: int) -> None:
    """How many upcoming decoder layers stay on the GPU. ``--cached-layers``."""
    if count < 1 or count > DECODER_LAYER_COUNT:
        raise ValueError(
            f"--cached-layers must be from 1 to {DECODER_LAYER_COUNT}, got {count}"
        )
    global _cached_layers
    _cached_layers = count


def cached_layers() -> int:
    return _cached_layers


def compute_dtype() -> torch.dtype:
    """bfloat16 when the GPU can run it, otherwise float16. Both are 2 bytes."""
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def apply_compute_precision(config: Any) -> torch.dtype:
    """Point a checkpoint config at the compute dtype before the network is built."""
    dtype = compute_dtype()
    if dtype != torch.float16:
        return dtype
    if isinstance(config, dict):
        if config.get("precision", "bfloat16") == "bfloat16":
            config["precision"] = "float16"
        return dtype
    if getattr(config, "precision", "bfloat16") == "bfloat16":
        config.precision = "float16"
    return dtype


def minimum_cached_layers(transfer_seconds: float, per_layer_seconds: float) -> int:
    """Smallest window whose other layers hide one layer copy. Capped at 36.

    The copy of the layer ``n`` ahead has ``n - 1`` layer-runs to finish. At 36
    every layer is already on the GPU, so nothing is copied mid-step.
    """
    if transfer_seconds < 0 or per_layer_seconds <= 0:
        raise ValueError(
            f"times must be non-negative and per-layer time positive, "
            f"got transfer={transfer_seconds}, per-layer={per_layer_seconds}"
        )
    needed = math.ceil(transfer_seconds / per_layer_seconds) + 1
    return min(DECODER_LAYER_COUNT, max(1, needed))


def default_benchmark_config_path() -> Path:
    """Machine-local benchmark file. ``SURROUND_LAYER_WINDOW_CONFIG`` overrides it."""
    override = os.environ.get(CONFIG_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "surround" / "layer_window.json"


def benchmark_config_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    return default_benchmark_config_path()


def dtype_name(dtype: torch.dtype | None = None) -> str:
    chosen = compute_dtype() if dtype is None else dtype
    return str(chosen).removeprefix("torch.")


def current_device_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(torch.cuda.current_device())


def choose_cached_layers(
    transfer_s: float,
    per_layer_s: float,
    layer_gb: float,
    total_vram_gb: float | None,
) -> tuple[int, str]:
    """Window to save. A copy at least as slow as one layer still recommends 2.

    ``n = 2`` keeps one layer running while the next copy is in flight. The
    forward may wait when the copy is the slower of the two. Half of VRAM is
    left for the non-layer weights and the activations, so ``n`` can drop.
    """
    if transfer_s < 0 or per_layer_s <= 0 or layer_gb <= 0:
        raise ValueError(
            f"times must be non-negative, per-layer time and layer size positive, "
            f"got transfer={transfer_s}, per-layer={per_layer_s}, layer_gb={layer_gb}"
        )
    if transfer_s == 0:
        count, bottleneck = 1, "compute"
    elif transfer_s < per_layer_s:
        count, bottleneck = 2, "compute"
    else:
        count, bottleneck = 2, "pcie"
    if total_vram_gb is not None:
        if total_vram_gb <= 0:
            raise ValueError(f"total VRAM must be positive, got {total_vram_gb}")
        budget = 0.5 * total_vram_gb
        while count > 1 and (count + 1) * layer_gb > budget:
            count -= 1
    return count, bottleneck


# Video tokens in an 81-frame clip. The prompt and the input photos add more.
STANDARD_CLIP_TOKENS = {
    "960p_81f": 37_800,
    "1440p_81f": 85_050,
}


def summarize_layer_timing(
    tokens: int,
    transfer_s: float,
    compute_s: float,
    layer_gb: float,
    total_vram_gb: float | None,
) -> dict[str, Any]:
    """Copy versus one layer forward, and whether this token count settles a real clip."""
    suggested, bottleneck = choose_cached_layers(
        transfer_s, compute_s, layer_gb, total_vram_gb
    )
    copy_hidden = transfer_s < compute_s
    stall_s = max(0.0, transfer_s - compute_s)
    effective_s = max(transfer_s, compute_s)
    stall_pct = (100.0 * stall_s / effective_s) if effective_s > 0 else 0.0
    step_s = DECODER_LAYER_COUNT * effective_s
    targets: dict[str, str] = {}
    for label, target_tokens in STANDARD_CLIP_TOKENS.items():
        if tokens >= target_tokens:
            targets[label] = "measured"
        elif copy_hidden:
            targets[label] = "decisive_copy_hidden"
        else:
            targets[label] = "not_decisive"
    return {
        "copy_hidden": copy_hidden,
        "stall_per_layer_s": stall_s,
        "stall_pct": stall_pct,
        "bottleneck": bottleneck,
        "suggested_cached_layers": suggested,
        "estimated_step_s": step_s,
        "estimated_40_step_s": 40 * step_s,
        "estimated_4_step_s": 4 * step_s,
        "target_verdicts": targets,
    }


def save_benchmark_config(data: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write the benchmark file. The replace is atomic on one filesystem."""
    target = benchmark_config_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def load_benchmark_config(path: str | Path | None = None) -> dict[str, Any] | None:
    """The saved benchmark, or None when it is missing, unreadable, or the wrong version."""
    target = benchmark_config_path(path)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != BENCHMARK_CONFIG_VERSION:
        return None
    return data


def _clip_token_floor(clip_height: int | None) -> int | None:
    if clip_height == 960:
        return STANDARD_CLIP_TOKENS["960p_81f"]
    if clip_height == 1440:
        return STANDARD_CLIP_TOKENS["1440p_81f"]
    return None


def _clip_profile(profiles: object, min_tokens: int) -> dict[str, Any] | None:
    """The shortest saved profile that is at least as long as the clip."""
    if not isinstance(profiles, dict):
        return None
    chosen: dict[str, Any] | None = None
    chosen_tokens: int | None = None
    for profile in profiles.values():
        if not isinstance(profile, dict):
            continue
        tokens = profile.get("tokens")
        peak = profile.get("peak_vram_gb")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < min_tokens:
            continue
        if isinstance(peak, bool) or not isinstance(peak, (int, float)):
            continue
        if chosen_tokens is None or tokens < chosen_tokens:
            chosen = profile
            chosen_tokens = tokens
    return chosen


def _lower_for_clip_peak(
    count: int,
    data: dict[str, Any],
    clip_height: int | None,
) -> tuple[int, bool]:
    """Drop layers while the measured clip peak plus the extra weights exceed VRAM.

    The benchmark peak holds one layer. Each extra cached layer adds ``layer_gb``.
    A profile shorter than the clip is ignored.
    """
    floor = _clip_token_floor(clip_height)
    if floor is None:
        return count, False
    profile = _clip_profile(data.get("profiles"), floor)
    device = data.get("device")
    layer_gb = data.get("layer_gb")
    if profile is None or not isinstance(device, dict):
        return count, False
    peak = float(profile["peak_vram_gb"])
    total = device.get("total_vram_gb")
    if (
        isinstance(layer_gb, bool)
        or not isinstance(layer_gb, (int, float))
        or isinstance(total, bool)
        or not isinstance(total, (int, float))
        or layer_gb <= 0
        or total <= 0
    ):
        return count, False
    lowered = count
    while lowered > 1 and peak + (lowered - 1) * float(layer_gb) > float(total):
        lowered -= 1
    return lowered, lowered < count


def resolve_cached_layers(
    explicit: int | None,
    config_path: str | Path | None = None,
    device_name: str | None = None,
    dtype: str | None = None,
    clip_height: int | None = None,
) -> tuple[int, str, bool]:
    """CLI flag, then a saved config for this GPU and dtype, then 10.

    A clip-sized profile can lower the saved count when that clip's measured
    peak plus the extra layer weights would exceed the GPU memory. The flag
    says whether that lowering happened.
    """
    if explicit is not None:
        set_cached_layers(explicit)
        return explicit, "cli", False
    path = benchmark_config_path(config_path)
    data = load_benchmark_config(path)
    name = current_device_name() if device_name is None else device_name
    precision = dtype_name() if dtype is None else dtype
    if data is not None and name is not None:
        device = data.get("device")
        count = data.get("default_cached_layers")
        if (
            isinstance(device, dict)
            and device.get("name") == name
            and device.get("dtype") == precision
            and isinstance(count, int)
            and not isinstance(count, bool)
            and 1 <= count <= DECODER_LAYER_COUNT
        ):
            count, lowered = _lower_for_clip_peak(count, data, clip_height)
            return count, f"benchmark:{path}", lowered
    return DEFAULT_CACHED_LAYERS, "default", False


def benchmark_measured_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def inference_residency(model: Any) -> bool:
    """The window runs for inference only. Training keeps every layer where it is."""
    if torch.is_grad_enabled():
        return False
    parallel = getattr(getattr(model, "config", None), "parallelism", None)
    if parallel is None:
        return False
    if isinstance(parallel, dict):
        return bool(parallel.get("enable_inference_mode", False))
    return bool(getattr(parallel, "enable_inference_mode", False))


def _move_vae_scale(wan: Any, device: torch.device | str, dtype: torch.dtype) -> None:
    """``WanVAE.scale`` is the mean and inverse-std pair, not a submodule."""
    scale = getattr(wan, "scale", None)
    if not isinstance(scale, tuple):
        return
    moved = []
    for item in scale:
        if torch.is_tensor(item):
            item = item.to(device=device, dtype=dtype)
        moved.append(item)
    wan.scale = tuple(moved)


def _vae_parameter_device(parameters: nn.Module | None, wan: Any) -> torch.device:
    if isinstance(parameters, nn.Module):
        try:
            return next(parameters.parameters()).device
        except StopIteration:
            pass
    return torch.device(getattr(wan, "device", "cpu"))


def align_vae_dtype(tokenizer: Any, dtype: torch.dtype) -> None:
    """The Wan VAE is constructed as bfloat16 and does not read ``config.precision``."""
    wan = getattr(tokenizer, "model", None)
    if wan is None or not hasattr(wan, "dtype"):
        return
    wan.dtype = dtype
    parameters = getattr(wan, "model", None)
    if isinstance(parameters, nn.Module):
        parameters.to(dtype=dtype)
    _move_vae_scale(wan, _vae_parameter_device(parameters, wan), dtype)
    if getattr(wan, "is_amp", False):
        wan.context = torch.amp.autocast("cuda", dtype=dtype)


def cast_floating(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if tensor.is_floating_point() and tensor.dtype != dtype:
        return tensor.to(dtype=dtype)
    return tensor


def cast_hidden_pack(pack: Any, dtype: torch.dtype) -> None:
    """The two streams a decoder layer reads. Other pack entries are indexes."""
    if not isinstance(pack, dict):
        return
    for key in ("causal_seq", "full_only_seq"):
        value = pack.get(key)
        if torch.is_tensor(value):
            pack[key] = cast_floating(value, dtype)


def _cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu() if value.is_cuda else value
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def release_pixel_frames(model: Any, result: Any, data_batch: dict[str, Any]) -> None:
    """Latents are encoded. The pixel frames are not read again on the GPU."""
    raw = getattr(result, "raw_state_vision", None)
    if raw is not None:
        result.raw_state_vision = _cpu_tree(raw)
    for key in (getattr(model, "input_video_key", None), getattr(model, "input_image_key", None)):
        if key is not None and key in data_batch:
            data_batch[key] = _cpu_tree(data_batch[key])


def text_model_of(network: nn.Module) -> nn.Module:
    language = network.language_model
    return language.model if hasattr(language, "model") else language


def _pin(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "cpu" and not tensor.is_pinned():
        return tensor.pin_memory()
    return tensor


class LayerWindow:
    """The next ``count`` decoder layers stay on the GPU.

    Finishing layer ``i`` frees it and starts the copy of layer ``i + count``,
    wrapping into the next sampling step. The copy uses its own stream, so it
    overlaps the layers already cached. Each layer keeps one pinned CPU copy,
    so the trip back to the GPU does not allocate pageable memory.
    """

    def __init__(self, layers: nn.ModuleList, count: int, device: torch.device):
        if count < 1 or count > len(layers):
            raise ValueError(f"cached layers must be from 1 to {len(layers)}, got {count}")
        self.layers = layers
        self.count = count
        self.device = device
        self._on_gpu: set[int] = set()
        self._events: dict[int, torch.cuda.Event] = {}
        self._cpu_ready: dict[int, torch.cuda.Event] = {}
        self._stream = torch.cuda.Stream(device=device)
        self._ready = False
        self._installed: list[tuple[nn.Module, Callable[..., Any]]] = []
        # name -> pinned CPU storage, one dict per layer. This is the home copy.
        self._home: list[dict[str, torch.Tensor]] = []
        for layer in layers:
            home: dict[str, torch.Tensor] = {}
            for name, parameter in layer.named_parameters():
                parameter.data = _pin(parameter.data)
                home[name] = parameter.data
            for name, buffer in layer.named_buffers():
                buffer.data = _pin(buffer.data)
                home[f"buffer:{name}"] = buffer.data
            self._home.append(home)

    def install(self) -> None:
        for index, layer in enumerate(self.layers):
            original = layer.forward
            layer.forward = self._wrap(index, original)  # type: ignore[method-assign]
            self._installed.append((layer, original))

    def remove(self) -> None:
        for layer, original in self._installed:
            layer.forward = original  # type: ignore[method-assign]
        self._installed.clear()
        self.park()

    def park(self) -> None:
        """Every decoder layer back to CPU. Used around VAE encode and decode."""
        if self._stream is not None:
            self._stream.synchronize()
        # Rebinding drops the GPU weights. Wait until any in-flight forward is done.
        torch.cuda.current_stream(self.device).synchronize()
        self._events.clear()
        self._cpu_ready.clear()
        for index in list(self._on_gpu):
            self._move(index, "cpu")
        self._on_gpu.clear()
        self._ready = False
        torch.cuda.empty_cache()

    def _wrap(self, index: int, original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self._before(index, args, kwargs)
            try:
                return original(*args, **kwargs)
            finally:
                self._after(index)

        return wrapped

    def _before(self, index: int, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not self._ready:
            for slot in range(self.count):
                self._move(slot, self.device)
            torch.cuda.current_stream(self.device).synchronize()
            self._ready = True
        event = self._events.pop(index, None)
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        if index not in self._on_gpu:
            self._move(index, self.device)
        dtype = next(self.layers[index].parameters()).dtype
        if args:
            cast_hidden_pack(args[0], dtype)
            # RoPE packs travel with the hidden state and have to match the weights.
            if len(args) > 2 and isinstance(args[2], tuple):
                for pack in args[2]:
                    cast_hidden_pack(pack, dtype)
        condition = kwargs.get("generation_condition")
        if torch.is_tensor(condition):
            kwargs["generation_condition"] = cast_floating(condition, dtype)

    def _after(self, index: int) -> None:
        # Every layer is already resident. Nothing to copy, and nothing to evict.
        if self.count >= len(self.layers):
            return
        self._move(index, "cpu")
        # The forward is queued on this stream. The inbound copy waits for it,
        # then reuses that block, so the window stays at ``count`` layers.
        freed = torch.cuda.Event()
        freed.record(torch.cuda.current_stream(self.device))
        self._cpu_ready[index] = freed
        self._prefetch((index + self.count) % len(self.layers))

    def _prefetch(self, index: int) -> None:
        if index in self._on_gpu:
            return
        ready = self._cpu_ready.pop(index, None)
        # Capture the forward's stream before the copy stream becomes current.
        compute_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._stream):
            if ready is not None:
                self._stream.wait_event(ready)
            self._move(index, self.device, compute_stream)
            event = torch.cuda.Event()
            event.record(self._stream)
        self._events[index] = event

    def _move(
        self,
        index: int,
        device: torch.device | str,
        compute_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Copy one layer between its pinned CPU home and ``device``.

        GPU storage is fresh. CPU storage is the home allocated at install, so a
        later copy onto the GPU can be non-blocking. Weights do not change, so
        the trip home rebinds that CPU copy and does not read the GPU again.
        """
        layer = self.layers[index]
        home = self._home[index]
        target = torch.device(device)
        if target.type == "cuda":
            if compute_stream is None:
                compute_stream = torch.cuda.current_stream(self.device)
            self._copy_to_gpu(layer, home, compute_stream)
            self._on_gpu.add(index)
            return
        self._copy_to_home(layer, home)
        self._on_gpu.discard(index)

    def _copy_to_gpu(
        self,
        layer: nn.Module,
        home: dict[str, torch.Tensor],
        compute_stream: torch.cuda.Stream,
    ) -> None:
        for name, parameter in layer.named_parameters():
            source = home[name]
            if parameter.data.data_ptr() == source.data_ptr() or parameter.data.device.type != "cuda":
                gpu = torch.empty(source.shape, dtype=source.dtype, device=self.device)
                gpu.copy_(source, non_blocking=True)
                gpu.record_stream(compute_stream)
                parameter.data = gpu
        for name, buffer in layer.named_buffers():
            source = home[f"buffer:{name}"]
            if buffer.data.data_ptr() == source.data_ptr() or buffer.data.device.type != "cuda":
                gpu = torch.empty(source.shape, dtype=source.dtype, device=self.device)
                gpu.copy_(source, non_blocking=True)
                gpu.record_stream(compute_stream)
                buffer.data = gpu

    def _copy_to_home(self, layer: nn.Module, home: dict[str, torch.Tensor]) -> None:
        for name, parameter in layer.named_parameters():
            source = home[name]
            if parameter.data.data_ptr() != source.data_ptr():
                if parameter.data.is_cuda:
                    parameter.data.record_stream(torch.cuda.current_stream(parameter.data.device))
                parameter.data = source
        for name, buffer in layer.named_buffers():
            source = home[f"buffer:{name}"]
            if buffer.data.data_ptr() != source.data_ptr():
                if buffer.data.is_cuda:
                    buffer.data.record_stream(torch.cuda.current_stream(buffer.data.device))
                buffer.data = source


def _skipped_modules(text: nn.Module, network: nn.Module) -> set[int]:
    """Layers, the prompt embedding, the vision encoder and the output head.

    Those are parked on CPU. The window and the prompt hook move them.
    """
    language = network.language_model
    roots: list[nn.Module] = list(text.layers)
    roots.append(text.embed_tokens)
    for extra in (getattr(language, "visual", None), getattr(language, "lm_head", None)):
        if isinstance(extra, nn.Module):
            roots.append(extra)
    skipped: set[int] = set()
    for root in roots:
        skipped.update(id(module) for module in root.modules())
    return skipped


def _cast_parameters(module: nn.Module, dtype: torch.dtype) -> None:
    """Cast weights only. Float32 buffers, such as RoPE ``inv_freq``, stay float32."""
    for parameter in module.parameters():
        if parameter.is_floating_point() and parameter.dtype != dtype:
            parameter.data = parameter.data.to(dtype=dtype)


def _place_running_weights(
    network: nn.Module,
    text: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Put every weight the forward runs on the GPU, except the parked ones."""
    skipped = _skipped_modules(text, network)
    for module in network.modules():
        if id(module) in skipped:
            continue
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.to(device=device, dtype=dtype)
        for buffer in module.buffers(recurse=False):
            # RoPE frequencies are float32 and the rotary forward asserts that.
            if buffer.is_floating_point() and buffer.dtype != torch.float32:
                buffer.data = buffer.data.to(device=device, dtype=dtype)
            else:
                buffer.data = buffer.data.to(device=device)


def _move_module(module: nn.Module | None, device: torch.device | str) -> None:
    if module is None:
        return
    module.to(device=device)


class StageResidency:
    """Parks everything a stage is not using, and installs the decoder window."""

    def __init__(self, model: Any):
        self.model = model
        self.dtype = model.precision
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.window: LayerWindow | None = None
        self._prepared = False
        self._encode_text: Callable[..., Any] | None = None

    def prepare(self) -> None:
        if self._prepared:
            return
        network = self.model.net
        _cast_parameters(network, self.dtype)
        text = text_model_of(network)
        language = network.language_model
        _move_module(getattr(language, "visual", None), "cpu")
        _move_module(getattr(language, "lm_head", None), "cpu")
        _move_module(text.embed_tokens, "cpu")
        # Decoder layers stay on CPU and the window brings up the next few.
        # The latent projections and the final norms run on the hidden state,
        # so they stay on the GPU for the denoise.
        _place_running_weights(network, text, self.device, self.dtype)
        rotary = getattr(text, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "init_weights"):
            rotary.init_weights(buffer_device=self.device)
        for layer in text.layers:
            layer.to(device="cpu")
        align_vae_dtype(self.model.tokenizer_vision_gen, self.dtype)
        count = min(cached_layers(), len(text.layers))
        self.window = LayerWindow(text.layers, count, self.device)
        self.window.install()
        self._hook_prompt_embedding(network, text)
        self._prepared = True
        torch.cuda.empty_cache()

    def _hook_prompt_embedding(self, network: nn.Module, text: nn.Module) -> None:
        original = network._encode_text
        device = self.device

        def _encode_text(*args: Any, **kwargs: Any) -> Any:
            text.embed_tokens.to(device=device)
            try:
                return original(*args, **kwargs)
            finally:
                text.embed_tokens.to(device="cpu")
                torch.cuda.empty_cache()

        network._encode_text = _encode_text  # type: ignore[method-assign]
        self._encode_text = original

    def vae_to(self, device: torch.device | str) -> None:
        tokenizer = self.model.tokenizer_vision_gen
        if isinstance(tokenizer, nn.Module):
            tokenizer.to(device=device)
        wan = getattr(tokenizer, "model", None)
        parameters = getattr(wan, "model", None)
        if isinstance(parameters, nn.Module):
            parameters.to(device=device)
        if wan is not None and hasattr(wan, "dtype"):
            _move_vae_scale(wan, device, wan.dtype)
        torch.cuda.empty_cache()

    def layers_to_cpu(self) -> None:
        if self.window is not None:
            self.window.park()

    def cast_latent(self, latent: torch.Tensor) -> torch.Tensor:
        vae_dtype = self.model.tokenizer_vision_gen.dtype
        return cast_floating(latent, vae_dtype)

