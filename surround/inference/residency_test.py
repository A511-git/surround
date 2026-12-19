# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Window size from copy time and layer time."""

from surround.inference.residency import minimum_cached_layers


def test_minimum_cached_layers_hides_one_copy() -> None:
    # One layer of compute hides nothing, so the window is the copy plus that layer.
    assert minimum_cached_layers(0.1, 0.1) == 2
    assert minimum_cached_layers(0.09, 0.1) == 2
    assert minimum_cached_layers(1.0, 0.1) == 11


def test_minimum_cached_layers_caps_at_every_layer() -> None:
    assert minimum_cached_layers(100.0, 0.1) == 36
    assert minimum_cached_layers(0.0, 0.1) == 1


def test_cached_layers_bounds() -> None:
    from surround.inference.residency import cached_layers, set_cached_layers

    previous = cached_layers()
    try:
        set_cached_layers(10)
        assert cached_layers() == 10
        set_cached_layers(36)
        assert cached_layers() == 36
        for bad in (0, 37):
            try:
                set_cached_layers(bad)
            except ValueError:
                continue
            raise AssertionError(bad)
    finally:
        set_cached_layers(previous)


def test_window_refills_the_next_step() -> None:
    layers = 36
    count = 10
    on_gpu = set(range(count))
    for _ in range(2):
        for index in range(layers):
            assert index in on_gpu
            on_gpu.remove(index)
            nxt = (index + count) % layers
            assert nxt not in on_gpu
            on_gpu.add(nxt)
            assert len(on_gpu) == count
    assert on_gpu == set(range(count))


def test_float32_rope_buffer_survives_the_dtype_cast() -> None:
    import torch
    from torch import nn

    from surround.inference.residency import _cast_parameters, _place_running_weights

    class Text(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2, 2)])
            self.embed_tokens = nn.Embedding(3, 2)
            self.proj = nn.Linear(2, 2)
            self.register_buffer("inv_freq", torch.arange(4, dtype=torch.float32))

    class Language(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Text()
            self.lm_head = nn.Linear(2, 3)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = Language()

    net = Net()
    text = net.language_model.model
    _cast_parameters(net, torch.bfloat16)
    _place_running_weights(net, text, torch.device("cpu"), torch.bfloat16)
    assert text.inv_freq.dtype == torch.float32
    assert text.proj.weight.dtype == torch.bfloat16


def test_copy_to_home_keeps_the_pinned_weights() -> None:
    import torch
    from torch import nn

    from surround.inference.residency import LayerWindow

    layer = nn.Linear(2, 2)
    home = {
        "weight": layer.weight.data.detach().clone(),
        "bias": layer.bias.data.detach().clone(),
    }
    before = home["weight"].clone()
    # A different tensor stands in for the GPU copy. Eviction must not write it home.
    layer.weight.data = home["weight"] + 1
    layer.bias.data = home["bias"] + 1
    window = LayerWindow.__new__(LayerWindow)
    window._copy_to_home(layer, home)
    assert layer.weight.data.data_ptr() == home["weight"].data_ptr()
    assert layer.bias.data.data_ptr() == home["bias"].data_ptr()
    assert torch.equal(home["weight"], before)


def test_before_loads_a_layer_that_is_not_on_the_gpu() -> None:
    import torch
    from torch import nn

    if not torch.cuda.is_available():
        return

    from surround.inference.residency import LayerWindow

    layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    window = LayerWindow(layers, 1, torch.device("cuda"))
    window._ready = True
    window._before(1, (), {})
    assert 1 in window._on_gpu
    assert layers[1].weight.device.type == "cuda"
    window.park()


def test_vae_scale_follows_the_weights() -> None:
    import torch

    from surround.inference.residency import _move_vae_scale

    class Wan:
        dtype = torch.float16
        scale = (
            torch.zeros(4, dtype=torch.bfloat16),
            torch.ones(4, dtype=torch.bfloat16),
        )

    wan = Wan()
    _move_vae_scale(wan, "cpu", torch.float16)
    assert wan.scale[0].dtype == torch.float16
    assert wan.scale[1].dtype == torch.float16


def _saved_config(path, *, name: str = "Test GPU", dtype: str = "bfloat16", count: int = 2) -> None:
    from surround.inference.residency import save_benchmark_config

    save_benchmark_config(
        {
            "version": 1,
            "device": {"name": name, "dtype": dtype, "total_vram_gb": 24.0},
            "default_cached_layers": count,
            "profiles": {},
        },
        path,
    )


def test_benchmark_config_round_trip_and_corrupt_json() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import load_benchmark_config, save_benchmark_config

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        save_benchmark_config({"version": 1, "default_cached_layers": 2}, path)
        loaded = load_benchmark_config(path)
        assert loaded is not None
        assert loaded["default_cached_layers"] == 2
        path.write_text("{", encoding="utf-8")
        assert load_benchmark_config(path) is None


def test_resolve_cached_layers_precedence() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        _saved_config(path, count=2)
        count, source, lowered = resolve_cached_layers(4, path, "Test GPU", "bfloat16")
        assert (count, source, lowered) == (4, "cli", False)
        count, source, lowered = resolve_cached_layers(None, path, "Test GPU", "bfloat16")
        assert count == 2
        assert source == f"benchmark:{path}"
        assert lowered is False
        count, source, lowered = resolve_cached_layers(None, path, "Other GPU", "bfloat16")
        assert (count, source, lowered) == (10, "default", False)
        count, source, lowered = resolve_cached_layers(None, path, "Test GPU", "float16")
        assert (count, source, lowered) == (10, "default", False)
        missing = Path(folder) / "missing.json"
        count, source, lowered = resolve_cached_layers(None, missing, "Test GPU", "bfloat16")
        assert (count, source, lowered) == (10, "default", False)


def test_choose_cached_layers_recommends_two_and_respects_vram() -> None:
    from surround.inference.residency import choose_cached_layers

    assert choose_cached_layers(0.05, 0.10, 0.79, 24.0) == (2, "compute")
    assert choose_cached_layers(0.10, 0.10, 0.79, 24.0) == (2, "pcie")
    assert choose_cached_layers(0.20, 0.10, 0.79, 24.0) == (2, "pcie")
    # Half of 4 GB holds two 1 GB layers, so n drops from 2 to 1.
    assert choose_cached_layers(0.20, 0.10, 1.0, 4.0) == (1, "pcie")


def test_resolve_cached_layers_rejects_boolean_count() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers, save_benchmark_config

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        save_benchmark_config(
            {
                "version": 1,
                "device": {"name": "Test GPU", "dtype": "bfloat16"},
                "default_cached_layers": True,
                "profiles": {},
            },
            path,
        )
        count, source, lowered = resolve_cached_layers(None, path, "Test GPU", "bfloat16")
        assert (count, source, lowered) == (10, "default", False)


def test_summarize_layer_timing_compute_bound() -> None:
    from surround.inference.residency import summarize_layer_timing

    summary = summarize_layer_timing(256, 0.05, 0.10, 0.79, 24.0)
    assert summary["copy_hidden"] is True
    assert summary["stall_pct"] == 0.0
    assert summary["target_verdicts"] == {
        "960p_81f": "decisive_copy_hidden",
        "1440p_81f": "decisive_copy_hidden",
    }
    assert summary["estimated_step_s"] == 36 * 0.10
    assert summary["estimated_40_step_s"] == 40 * 36 * 0.10
    assert summary["estimated_4_step_s"] == 4 * 36 * 0.10


def test_summarize_layer_timing_pcie_bound() -> None:
    from surround.inference.residency import summarize_layer_timing

    short = summarize_layer_timing(256, 0.20, 0.10, 0.79, 24.0)
    assert short["copy_hidden"] is False
    assert short["stall_per_layer_s"] > 0
    assert short["stall_pct"] > 0
    assert short["suggested_cached_layers"] == 2
    assert short["target_verdicts"] == {
        "960p_81f": "not_decisive",
        "1440p_81f": "not_decisive",
    }
    measured = summarize_layer_timing(37_800, 0.20, 0.10, 0.79, 24.0)
    assert measured["target_verdicts"]["960p_81f"] == "measured"
    assert measured["target_verdicts"]["1440p_81f"] == "not_decisive"


def _clip_config(path, *, tokens: int, peak_vram_gb: float, total_vram_gb: float = 24.0) -> None:
    from surround.inference.residency import save_benchmark_config

    save_benchmark_config(
        {
            "version": 1,
            "device": {"name": "Test GPU", "dtype": "bfloat16", "total_vram_gb": total_vram_gb},
            "layer_gb": 0.79,
            "default_cached_layers": 2,
            "profiles": {
                str(tokens): {"tokens": tokens, "peak_vram_gb": peak_vram_gb},
            },
        },
        path,
    )


def test_clip_peak_keeps_two_when_the_window_fits() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        _clip_config(path, tokens=37_800, peak_vram_gb=10.0)
        count, source, lowered = resolve_cached_layers(
            None, path, "Test GPU", "bfloat16", clip_height=960
        )
        assert count == 2
        assert source == f"benchmark:{path}"
        assert lowered is False


def test_clip_peak_lowers_the_window_when_vram_is_tight() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        # One layer already uses 23.5 GB. A second 0.79 GB layer does not fit in 24 GB.
        _clip_config(path, tokens=37_800, peak_vram_gb=23.5, total_vram_gb=24.0)
        count, _source, lowered = resolve_cached_layers(
            None, path, "Test GPU", "bfloat16", clip_height=960
        )
        assert count == 1
        assert lowered is True


def test_short_profile_does_not_lower_a_clip_window() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        _clip_config(path, tokens=256, peak_vram_gb=23.5, total_vram_gb=24.0)
        for height in (960, 1440):
            count, _source, lowered = resolve_cached_layers(
                None, path, "Test GPU", "bfloat16", clip_height=height
            )
            assert count == 2
            assert lowered is False


def test_explicit_cached_layers_beats_a_tight_clip_peak() -> None:
    import tempfile
    from pathlib import Path

    from surround.inference.residency import resolve_cached_layers

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer_window.json"
        _clip_config(path, tokens=37_800, peak_vram_gb=23.5, total_vram_gb=24.0)
        count, source, lowered = resolve_cached_layers(
            4, path, "Test GPU", "bfloat16", clip_height=960
        )
        assert (count, source, lowered) == (4, "cli", False)
