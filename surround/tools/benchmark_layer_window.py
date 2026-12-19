# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Time one decoder layer against the CPU-to-GPU copy, and save a window.

The layer is the Qwen3-VL-8B shape Surround denoises with: understanding
attention, generation attention, both MLPs, and the two render adapters.
The copy is the same pinned CPU-to-GPU copy the window runs on its side stream.
The suggestion uses the copy timed while a layer forward is also running.
``--tokens`` may be one count or a comma list. Each count is stored as its own
profile. The saved ``default_cached_layers`` is the suggestion for the last count.

    python -m surround.tools.benchmark_layer_window --tokens 256
"""

from __future__ import annotations

import argparse
import statistics

import torch

from surround.inference.residency import (
    BENCHMARK_CONFIG_VERSION,
    STANDARD_CLIP_TOKENS,
    benchmark_config_path,
    benchmark_measured_at,
    current_device_name,
    dtype_name,
    load_benchmark_config,
    save_benchmark_config,
    summarize_layer_timing,
)


def _layer(dtype: torch.dtype) -> torch.nn.Module:
    from cosmos_framework.model.generator.mot.unified_mot import (
        LayerTypes,
        MoTDecoderLayer,
    )
    from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLTextConfig,
    )
    from surround.point_cloud_conditioning.model import POINT_CLOUD_ADAPTER_DIM

    # Qwen3-VL-8B text config, the generator's decoder shape.
    config = Qwen3VLTextConfig(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        attention_bias=False,
    )
    layer = MoTDecoderLayer(
        config,
        layer_idx=0,
        layer_types=LayerTypes("qwen3_vl_dense"),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
    )
    layer.enable_generation_token_conditioning(2 * POINT_CLOUD_ADAPTER_DIM)
    layer.to(dtype=dtype)
    return layer


def _forward_args(
    layer: torch.nn.Module,
    tokens: int,
    dtype: torch.dtype,
) -> tuple[object, object, tuple[object, object], torch.Tensor]:
    """One packed sequence, the same causal/full split a denoise step uses."""
    from cosmos_framework.data.generator.sequence_packing.runtime import from_all_seq
    from cosmos_framework.model.generator.mot.attention import build_packed_sequence
    from surround.point_cloud_conditioning.model import POINT_CLOUD_ADAPTER_DIM

    prompt_count = max(1, tokens // 8)
    video_count = tokens - prompt_count
    hidden = torch.randn(tokens, layer.hidden_size, device="cuda", dtype=dtype)
    pack, mask, _metadata = build_packed_sequence(
        "two_way",
        packed_sequence=hidden,
        attn_modes=["causal", "full"],
        split_lens=[prompt_count, video_count],
        sample_lens=[tokens],
        packed_und_token_indexes=torch.arange(prompt_count, device="cuda"),
        packed_gen_token_indexes=torch.arange(prompt_count, tokens, device="cuda"),
        num_heads=layer.self_attn.num_attention_heads,
        head_dim=layer.self_attn.head_dim,
        num_layers=1,
    )
    rope = torch.randn(tokens, layer.self_attn.head_dim, device="cuda", dtype=dtype)
    positions = (from_all_seq(rope, pack), from_all_seq(rope, pack))
    condition = torch.randn(
        pack["full_only_seq"].shape[0],
        2 * POINT_CLOUD_ADAPTER_DIM,
        device="cuda",
        dtype=dtype,
    )
    return pack, mask, positions, condition


def run_layer(
    layer: torch.nn.Module,
    pack: object,
    mask: object,
    positions: tuple[object, object],
    condition: torch.Tensor,
) -> None:
    layer(pack, mask, positions, generation_condition=condition)


def _sync() -> None:
    torch.cuda.synchronize()


def _pin_home(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    """One pinned CPU copy of every parameter and buffer, as the window keeps."""
    home: dict[str, torch.Tensor] = {}
    for name, parameter in layer.named_parameters():
        home[name] = parameter.data.detach().cpu().pin_memory()
    for name, buffer in layer.named_buffers():
        home[f"buffer:{name}"] = buffer.data.detach().cpu().pin_memory()
    return home


def _parse_tokens(text: str) -> list[int]:
    counts = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"--tokens must be counts of at least 2, got {text!r}")
        count = int(part)
        if count < 2:
            raise ValueError(f"--tokens must be at least 2, got {count}")
        counts.append(count)
    if not counts:
        raise ValueError("--tokens needs at least one count")
    return counts


def _median_solo_copy(home: dict[str, torch.Tensor], stream: torch.cuda.Stream) -> float:
    _copy_home(home, stream)
    stream.synchronize()
    samples = []
    for _ in range(3):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            started.record(stream)
        copies = _copy_home(home, stream)
        with torch.cuda.stream(stream):
            finished.record(stream)
        stream.synchronize()
        samples.append(started.elapsed_time(finished) / 1000.0)
        del copies
    return statistics.median(samples)


def _median_forward(
    layer: torch.nn.Module,
    pack: object,
    mask: object,
    positions: tuple[object, object],
    condition: torch.Tensor,
) -> float:
    for _ in range(2):
        run_layer(layer, pack, mask, positions, condition)
    _sync()
    samples = []
    for _ in range(10):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        run_layer(layer, pack, mask, positions, condition)
        finished.record()
        _sync()
        samples.append(started.elapsed_time(finished) / 1000.0)
    return statistics.median(samples)


def _median_overlapped_copy(
    home: dict[str, torch.Tensor],
    stream: torch.cuda.Stream,
    layer: torch.nn.Module,
    pack: object,
    mask: object,
    positions: tuple[object, object],
    condition: torch.Tensor,
) -> float:
    for _ in range(2):
        copies = _copy_home(home, stream)
        run_layer(layer, pack, mask, positions, condition)
        stream.synchronize()
        _sync()
        del copies
    samples = []
    for _ in range(5):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            started.record(stream)
        copies = _copy_home(home, stream)
        with torch.cuda.stream(stream):
            finished.record(stream)
        run_layer(layer, pack, mask, positions, condition)
        stream.synchronize()
        _sync()
        samples.append(started.elapsed_time(finished) / 1000.0)
        del copies
    return statistics.median(samples)


def _copy_home(home: dict[str, torch.Tensor], stream: torch.cuda.Stream) -> list[torch.Tensor]:
    """Fresh GPU tensors filled from the pinned home on ``stream``."""
    copies: list[torch.Tensor] = []
    with torch.cuda.stream(stream):
        for source in home.values():
            gpu = torch.empty(source.shape, dtype=source.dtype, device="cuda")
            gpu.copy_(source, non_blocking=True)
            copies.append(gpu)
    return copies


def _clip_phrase(verdicts: dict[str, str]) -> str:
    parts = []
    for label, tokens in STANDARD_CLIP_TOKENS.items():
        verdict = verdicts[label]
        if verdict == "measured":
            parts.append(f"{label} ({tokens}) was measured")
        elif verdict == "decisive_copy_hidden":
            parts.append(f"{label} ({tokens}) stays copy-hidden")
        else:
            parts.append(f"{label} ({tokens}) is not decided by this run")
    return "; ".join(parts)


def _print_verdict(tokens: int, summary: dict[str, object]) -> None:
    suggested = summary["suggested_cached_layers"]
    verdicts = summary["target_verdicts"]
    assert isinstance(verdicts, dict)
    clips = _clip_phrase(verdicts)
    if summary["copy_hidden"]:
        print(
            f"verdict {tokens}: the copy finished during the forward, stall 0%. "
            f"Saved window is {suggested}. {clips}."
        )
        return
    stall_ms = float(summary["stall_per_layer_s"]) * 1000.0
    print(
        f"verdict {tokens}: the copy was slower, stall {stall_ms:.1f} ms per layer "
        f"({float(summary['stall_pct']):.1f}%). Saved window is {suggested}. "
        f"A larger window gives the copy more time and costs about 0.79 GB of weight VRAM "
        f"per extra layer. {clips}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tokens",
        default="256",
        help="tokens in one layer's forward, or a comma list such as 256,1024",
    )
    parser.add_argument("--output", default=None, help="benchmark JSON path")
    parser.add_argument("--no-save", action="store_true", help="print the measurement and do not write the config")
    args = parser.parse_args()
    token_counts = _parse_tokens(args.tokens)
    if not torch.cuda.is_available():
        raise RuntimeError("the layer benchmark needs a GPU")

    dtype = torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16
    device_name = current_device_name()
    total_vram_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9
    layer = _layer(dtype)
    bytes_per_layer = sum(parameter.nbytes for parameter in layer.parameters())
    layer_gb = bytes_per_layer / 1e9

    layer.to(device="cpu")
    home = _pin_home(layer)
    copy_stream = torch.cuda.Stream()
    solo = _median_solo_copy(home, copy_stream)

    layer.to(device="cuda")
    profiles: dict[str, dict[str, object]] = {}
    suggested = 2
    rows: list[tuple[int, float, float, dict[str, object], float]] = []
    with torch.no_grad():
        for tokens in token_counts:
            torch.cuda.reset_peak_memory_stats()
            pack, mask, positions, condition = _forward_args(layer, tokens, dtype)
            compute = _median_forward(layer, pack, mask, positions, condition)
            overlapped = _median_overlapped_copy(
                home, copy_stream, layer, pack, mask, positions, condition
            )
            summary = summarize_layer_timing(
                tokens, overlapped, compute, layer_gb, total_vram_gb
            )
            suggested = int(summary["suggested_cached_layers"])
            peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
            profiles[str(tokens)] = {
                "tokens": tokens,
                "transfer_solo_s": solo,
                "transfer_overlapped_s": overlapped,
                "bandwidth_gb_s": layer_gb / solo if solo > 0 else 0.0,
                "compute_per_layer_s": compute,
                "peak_vram_gb": peak_vram_gb,
                **summary,
            }
            rows.append((tokens, overlapped, compute, summary, peak_vram_gb))

    print(
        "tokens  copy_s  compute_s  hidden  stall_pct  bottleneck  layers  "
        "step_s  step40_s  step4_s  peak_vram_gb"
    )
    for tokens, overlapped, compute, summary, peak_vram_gb in rows:
        hidden = "yes" if summary["copy_hidden"] else "no"
        print(
            f"{tokens}  {overlapped:.4f}  {compute:.4f}  {hidden}  "
            f"{float(summary['stall_pct']):.1f}  {summary['bottleneck']}  "
            f"{summary['suggested_cached_layers']}  {float(summary['estimated_step_s']):.4f}  "
            f"{float(summary['estimated_40_step_s']):.4f}  {float(summary['estimated_4_step_s']):.4f}  "
            f"{peak_vram_gb:.3f}"
        )
    for tokens, _overlapped, _compute, summary, _peak in rows:
        _print_verdict(tokens, summary)

    print(f"dtype: {dtype_name(dtype)}")
    print(f"device: {device_name}")
    if args.no_save:
        return

    path = benchmark_config_path(args.output)
    existing = load_benchmark_config(path)
    merged = dict(profiles)
    if existing is not None:
        device = existing.get("device")
        if (
            isinstance(device, dict)
            and device.get("name") == device_name
            and device.get("dtype") == dtype_name(dtype)
            and isinstance(existing.get("profiles"), dict)
        ):
            merged = {**existing["profiles"], **profiles}
    saved = save_benchmark_config(
        {
            "version": BENCHMARK_CONFIG_VERSION,
            "measured_at": benchmark_measured_at(),
            "device": {
                "name": device_name,
                "total_vram_gb": total_vram_gb,
                "dtype": dtype_name(dtype),
            },
            "layer_gb": layer_gb,
            "default_cached_layers": suggested,
            "profiles": merged,
        },
        path,
    )
    print(f"saved: {saved}")


if __name__ == "__main__":
    main()
