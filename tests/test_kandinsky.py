"""Natural (Kandinsky ImageSR 2.0): Creativity levels, the tile grid, the Hann blend and the engines.

The real model is only run by the gpu/slow test at the end (it needs the 8 GB download); everything
else uses stand-ins, so it runs anywhere.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from upscaler import kandinsky, sizing
from upscaler.config import Cancelled
from upscaler.hardware import Hardware, natural_support
from upscaler.kandinsky import base
from upscaler.kandinsky.base import NaturalUnavailable

MAC_24GB = Hardware("mps", "Apple M4 Pro", 24, "mac", True)
MAC_16GB = Hardware("mps", "Apple M4", 16, "mac", True)
MAC_8GB = Hardware("mps", "Apple M1", 8, "mac", True)
RTX_4090 = Hardware("cuda", "NVIDIA GeForce RTX 4090", 24, "windows", False)
RTX_3060 = Hardware("cuda", "NVIDIA GeForce RTX 3060", 12, "windows", False)
CPU_PC = Hardware("cpu", "Intel", 32, "windows", False)


def _no_progress(fraction, message):
    pass


# --- Creativity and timesteps ----------------------------------------------------------------


def test_default_creativity_is_the_release_timestep():
    # model_index.json at the pinned revision: one_step_t_by_factor 1: 0.05, 2: 0.15, 4: 0.244
    assert base.timestep(1, base.DEFAULT_CREATIVITY) == 0.05
    assert base.timestep(2, base.DEFAULT_CREATIVITY) == 0.15
    assert base.timestep(4, base.DEFAULT_CREATIVITY) == 0.244


def test_every_creativity_level_is_baked_into_the_model():
    for scale, values in base.CREATIVITY_TIMESTEPS.items():
        assert len(values) == base.CREATIVITY_LEVELS
        assert list(values) == sorted(values), scale  # more creativity, a bigger step
        for t in values:
            assert base.BAKED_TIMESTEPS[base.timestep_index(t)] == pytest.approx(t)


@pytest.mark.parametrize(("scale", "creativity"), [(3, 4), (4, -1), (4, 9), (8, 0)])
def test_timestep_rejects_what_the_model_cant_do(scale, creativity):
    with pytest.raises(ValueError):
        base.timestep(scale, creativity)


def test_timestep_index_rejects_an_unbaked_timestep():
    with pytest.raises(ValueError):
        base.timestep_index(0.5)


@pytest.mark.parametrize(
    ("fraction", "level"), [(0.0, 0), (0.05, 0), (0.1, 1), (0.25, 2), (0.5, 4), (0.75, 6), (1.0, 8), (2.0, 8), (-1, 0)]
)
def test_creativity_slider_maps_to_the_nine_levels(fraction, level):
    assert base.creativity_level(fraction) == level


# --- The tile grid ---------------------------------------------------------------------------


def test_tile_positions_end_flush_with_the_picture():
    assert base.tile_positions(256, 256, 192) == [0]
    assert base.tile_positions(100, 256, 192) == [0]
    assert base.tile_positions(1024, 256, 192) == [0, 192, 384, 576, 768]
    assert base.tile_positions(1000, 256, 192) == [0, 192, 384, 576, 744]


def test_tile_grid_matches_upstream():
    grid = base.tile_grid(795, 1024, 4)  # upstream: 256 px input tiles, stride 192
    assert grid.lq_tile == 256 and grid.count == 20
    assert grid.tops == [0, 192, 384, 539] and grid.lefts == [0, 192, 384, 576, 768]
    assert base.tile_grid(795, 1024, 2).count == 6
    assert base.tile_grid(2000, 3000, 1).count == 12


def test_small_pictures_are_padded_up_to_one_tile():
    grid = base.tile_grid(80, 100, 4)
    assert grid.count == 1 and grid.padded == (256, 256)


@pytest.mark.parametrize(("w", "h", "scale"), [(1024, 795, 4), (1024, 795, 2), (2048, 1536, 4), (100, 80, 4),
                                               (5000, 3000, 1), (257, 1025, 2)])  # fmt: skip
def test_sizing_counts_the_same_tiles_as_the_engine(w, h, scale):
    assert sizing.natural_tiles(w, h, scale) == base.tile_count(w, h, scale)


def test_sizing_uses_the_engines_tile_and_overlap():
    assert (sizing.NATURAL_TILE, sizing.NATURAL_OVERLAP) == (base.TILE, base.OVERLAP)


def test_hann_ramp_is_full_weight_along_the_pictures_edges():
    inner = base.hann_ramp(8, start_edge=False, end_edge=False)
    assert inner[0] == 0 and inner.max() == pytest.approx(1)
    assert np.allclose(base.hann_ramp(8, start_edge=True, end_edge=False)[:4], 1)
    assert np.allclose(base.hann_ramp(8, start_edge=False, end_edge=True)[4:], 1)


# --- The tiled run and the blend -------------------------------------------------------------


def _run(rgb, scale, infer, cancel=None):
    return base.run_tiles(rgb, scale, infer, progress=_no_progress, cancel=cancel or threading.Event())


def _identity(tile):
    """A 'model' that returns the tile it was given (the bicubic enlargement, or the crop at 1x)."""
    return tile[0].transpose(1, 2, 0)


def test_one_x_with_an_identity_model_gives_back_the_picture_exactly():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (1300, 2500, 3), dtype=np.uint8)  # 2 x 4 overlapping tiles

    out = _run(rgb, 1, _identity)

    assert np.array_equal(out, rgb)  # every overlap blends copies of the same pixels


@pytest.mark.parametrize(("w", "h", "scale"), [(1000, 700, 4), (900, 600, 2), (100, 80, 4), (300, 40, 2)])
def test_a_flat_picture_stays_flat_at_any_scale(w, h, scale):
    rgb = np.full((h, w, 3), (12, 130, 250), np.uint8)

    out = _run(rgb, scale, _identity)

    assert out.shape == (h * scale, w * scale, 3)
    assert np.array_equal(out, np.broadcast_to(np.array((12, 130, 250), np.uint8), out.shape))


def test_tiles_are_placed_where_they_belong():
    """Each tile's result is a flat colour of its own; the blend of a vertical edge between two tiles
    must rise smoothly from one to the other inside their overlap, and nowhere else."""
    rgb = np.zeros((256, 448, 3), np.uint8)  # 4x: two 256 px tiles across, overlapping by 64 px
    values = iter([0.0, 1.0])

    out = _run(rgb, 4, lambda tile: np.full((base.TILE, base.TILE, 3), next(values), np.float32))

    row = out[512, :, 0].astype(int)
    assert (row[:192 * 4] == 0).all() and (row[256 * 4 :] == 255).all()
    assert (np.diff(row) >= 0).all()  # a smooth, monotonic Hann cross-fade


def test_run_tiles_stops_on_cancel():
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        _run(np.zeros((300, 300, 3), np.uint8), 4, _identity, cancel)


def test_run_tiles_reports_a_broken_result():
    with pytest.raises(NaturalUnavailable):
        _run(np.zeros((100, 100, 3), np.uint8), 4, lambda tile: np.full((base.TILE, base.TILE, 3), np.nan, np.float32))


def test_prepare_tile_enlarges_with_bicubic_to_the_models_tile():
    crop = np.full((256, 256, 3), 128, np.uint8)
    tile = base.prepare_tile(crop, 4)
    assert tile.shape == (1, 3, base.TILE, base.TILE) and tile.dtype == np.float32
    assert np.allclose(tile, 128 / 255)
    assert base.prepare_tile(np.zeros((1024, 1024, 3), np.uint8), 1).shape == (1, 3, 1024, 1024)


def test_blender_refuses_tiles_out_of_order():
    blender = base.HannBlender(64, 32)
    ones = np.ones(32, np.float32)
    blender.add(0, 0, np.zeros((32, 32, 3), np.float32), ones, ones)
    blender.flush(32)
    with pytest.raises(ValueError):
        blender.add(0, 0, np.zeros((32, 32, 3), np.float32), ones, ones)  # rows already handed out
    with pytest.raises(ValueError, match="cover"):
        blender.flush(64)  # nothing was added below row 32


# --- Which engine, and where it runs ---------------------------------------------------------


@pytest.mark.parametrize(
    ("hardware", "ok"),
    [(MAC_24GB, True), (MAC_16GB, True), (MAC_8GB, False), (RTX_4090, True), (RTX_3060, False), (CPU_PC, False)],
)
def test_natural_support(hardware, ok):
    supported, reason = natural_support(hardware)
    assert supported is ok
    assert (reason == "") is ok
    if not ok:
        assert reason.startswith("Natural needs") and not reason.endswith(".")


def test_engine_per_computer():
    assert kandinsky.get_natural_engine(MAC_16GB).name == "mlx"
    assert kandinsky.get_natural_engine(RTX_4090).name == "torch"
    assert kandinsky.get_natural_engine(CPU_PC) is None
    assert kandinsky.get_natural_engine(MAC_16GB) is kandinsky.get_natural_engine(MAC_24GB)  # one per process


def test_mlx_engine_uses_8_bits_below_24_gb(monkeypatch):
    from upscaler.kandinsky import mlx_engine

    engine = mlx_engine.MLXNaturalEngine()
    monkeypatch.setattr(mlx_engine, "detect_hardware", lambda: MAC_16GB)
    assert engine.quantized
    monkeypatch.setattr(mlx_engine, "detect_hardware", lambda: MAC_24GB)
    assert not engine.quantized
    assert mlx_engine.MLXNaturalEngine(quantize=True).quantized


@pytest.mark.parametrize("engine_name", ["mlx", "torch"])
def test_engines_say_when_the_model_isnt_downloaded(monkeypatch, engine_name):
    monkeypatch.setattr(base, "weights_cached", lambda: False)
    engine = kandinsky._engine(engine_name)
    assert not engine.weights_present()
    with pytest.raises(NaturalUnavailable, match="hasn't been downloaded"):
        engine.upscale(np.zeros((8, 8, 3), np.uint8), 2, progress=_no_progress, cancel=threading.Event())


def test_release_without_a_loaded_model_is_harmless():
    for name in ("mlx", "torch"):
        kandinsky._engine(name).release()


# --- The download ----------------------------------------------------------------------------


def test_weight_files_add_up():
    assert base.DOWNLOAD_BYTES == 7_929_931_224 + 167_666_902
    assert all(len(f.sha256) == 64 for f in base.WEIGHT_FILES)


def test_a_damaged_download_is_removed(tmp_path):
    damaged = tmp_path / "weights.safetensors"
    damaged.write_bytes(b"not the model")
    with pytest.raises(NaturalUnavailable, match="damaged"):
        base._verify(damaged, base.VAE_FILE, _no_progress, 0, threading.Event())
    assert not damaged.exists()


def test_not_enough_disk_space_is_said_in_plain_words(monkeypatch, tmp_path):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(total=0, used=0, free=10**9))
    with pytest.raises(NaturalUnavailable, match="isn't enough free disk space for Natural"):
        base._check_disk_space(tmp_path, base.DOWNLOAD_BYTES)


def test_backup_exclusion_is_mac_only_and_never_fails(monkeypatch, tmp_path):
    import subprocess
    import sys

    calls = []
    monkeypatch.setattr(base, "_repo_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(sys, "platform", "darwin")
    base.exclude_from_backups()
    assert calls == [["tmutil", "addexclusion", str(tmp_path)]]
    monkeypatch.setattr(sys, "platform", "win32")
    base.exclude_from_backups()
    assert len(calls) == 1


# --- The real model (needs the download and a GPU) -------------------------------------------


@pytest.mark.gpu
@pytest.mark.slow
def test_real_model_enlarges_a_picture_naturally():
    """One real tile: the result must be the right size and much closer to the original than a plain
    resize is far from it (a sanity check of the whole engine, not a quality benchmark)."""
    from PIL import Image

    from upscaler.hardware import detect_hardware

    hardware = detect_hardware()
    engine = kandinsky.get_natural_engine(hardware)
    if engine is None or not natural_support(hardware)[0] or not engine.weights_present():
        pytest.skip("Natural isn't downloaded or can't run on this computer")
    y, x = np.mgrid[0:512, 0:512]
    original = np.stack([(x * 255 // 511), (y * 255 // 511), ((x + y) * 255 // 1022)], axis=-1).astype(np.uint8)
    small = np.asarray(Image.fromarray(original).resize((128, 128), Image.BOX))

    out = engine.upscale(small, 4, progress=_no_progress, cancel=threading.Event(), creativity=0)

    assert out.shape == original.shape
    assert np.abs(out.astype(int) - original).mean() < 6


def test_mlx_out_of_memory_is_reported_as_such(monkeypatch):
    from upscaler.kandinsky import mlx_engine

    engine = mlx_engine.MLXNaturalEngine(quantize=True, idle_seconds=60)
    monkeypatch.setattr(base, "weights_cached", lambda: True)
    monkeypatch.setattr(engine, "_load", lambda progress: None)
    monkeypatch.setattr(base, "run_tiles", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("[metal::malloc] out")))
    with pytest.raises(MemoryError):
        engine.upscale(np.zeros((8, 8, 3), np.uint8), 2, progress=_no_progress, cancel=threading.Event())


def test_default_preview_styles_leave_out_natural_until_downloaded(monkeypatch):
    from upscaler import preview

    class Engine:
        downloaded = False

        def weights_present(self):
            return self.downloaded

    engine = Engine()
    monkeypatch.setattr(preview, "get_natural_engine", lambda hw: engine)
    assert "natural:balanced" not in preview._check_routes(None, MAC_16GB)
    engine.downloaded = True
    assert "natural:balanced" in preview._check_routes(None, MAC_16GB)
    assert "natural:balanced" not in preview._check_routes(None, MAC_8GB)
