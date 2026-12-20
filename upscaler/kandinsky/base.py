"""What every Natural engine shares: Kandinsky ImageSR 2.0's weights, its Creativity levels, its
tile grid and its seam-free Hann blend.

Kandinsky ImageSR 2.0 (Kandinsky Lab, MIT licence) is a one-step diffusion transformer: the picture
is cut into overlapping tiles, each tile is enlarged to 1,024 px with a plain bicubic resize, encoded
by the FLUX.1 autoencoder (Apache-2.0), corrected in one step by the transformer, and decoded again.
One set of weights does 1x (clean up at the same size), 2x and 4x. Creativity 0..8 picks how far the
step may move from the picture: 0 keeps fine lettering and geometry strict, 4 is the calibrated
default, 8 invents the most new texture.

The tiles overlap by a quarter and are blended with boundary-aware Hann windows (the upstream
pipeline's own weights, also used by Upcello): smooth raised-cosine ramps inside the picture and full
weight along its edges, so neighbouring tiles' slightly different detail never shows a seam.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from upscaler.config import ProgressFn

REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
# The revision Upcello 1.1 pins: the BF16 release with 1x and baked visual modulation, after the 1x
# Creativity levels were recalibrated around t = 0.05. Its weights are the same files as every later
# revision's (only the model card changed), so a copy downloaded for another tool is found here.
REVISION = "7b97cf49816622f60b1b5282dab0e1d24b553171"


@dataclass(frozen=True)
class WeightFile:
    name: str  # path inside the repository
    size_bytes: int
    sha256: str


TRANSFORMER_FILE = WeightFile(
    "transformer/diffusion_pytorch_model.safetensors",
    7_929_931_224,
    "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af",
)
VAE_FILE = WeightFile(
    "vae/diffusion_pytorch_model.safetensors",
    167_666_902,
    "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
)
WEIGHT_FILES = (TRANSFORMER_FILE, VAE_FILE)
DOWNLOAD_BYTES = sum(f.size_bytes for f in WEIGHT_FILES)
DISK_MARGIN_BYTES = 1_000_000_000
STALE_PARTIAL_SECONDS = 10 * 60  # see seedvr2.base.remove_stale_partial_downloads

# The transformer (transformer/config.json at REVISION). 50 blocks of a 2,560-wide DiT; 20 heads of 128.
MODEL_DIM = 2560
FF_DIM = 10240
TIME_DIM = 512
NUM_BLOCKS = 50
AXES_DIMS = (32, 48, 48)  # rotary embedding: time, height, width; they add up to the head size
HEAD_DIM = sum(AXES_DIMS)
NUM_HEADS = MODEL_DIM // HEAD_DIM
LATENT_CHANNELS = 16
PATCH = 2  # each transformer token is 2x2 latent pixels
BAKED_TIMESTEPS = (
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15,
    0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
)  # fmt: skip
VAE_SCALING_FACTOR = 0.3611  # the pipeline scales FLUX latents by this, with no shift

TILE = 1024  # output pixels a side: the transformer's 128x128 latent
OVERLAP = 0.25  # of a tile, in the picture's own pixels; less shows the tile edges (upstream docs)
SCALES = (1, 2, 4)

# The calibrated one-step strengths for Creativity 0..8 at each scale (kandinsky_image_sr.pipeline
# CREATIVITY_TIMESTEPS). Level 4 is the default and the release's own t for that scale.
CREATIVITY_LEVELS = 9
DEFAULT_CREATIVITY = 4
CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


class NaturalUnavailable(Exception):
    """Natural can't run right now; ``reason`` is a short plain-English explanation."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NaturalEngine(Protocol):
    name: str  # "mlx" | "torch"

    def weights_present(self) -> bool: ...

    def download_weights(self, progress: ProgressFn, cancel: threading.Event) -> None: ...

    def upscale(
        self, rgb: np.ndarray, scale: int, *, progress: ProgressFn, cancel: threading.Event, creativity: int = 4
    ) -> np.ndarray:
        """`rgb` (H, W, 3) uint8 made exactly `scale` (1, 2 or 4) times bigger, or cleaned up at its own
        size for 1. `creativity` is the level 0..8."""
        ...

    def release(self) -> None:
        """Free memory kept between pictures now; the engine loads again when Natural next runs."""
        ...


def timestep(scale: int, creativity: int) -> float:
    """The one-step strength for `scale` at Creativity `creativity` (0..8)."""
    if scale not in CREATIVITY_TIMESTEPS:
        raise ValueError(f"Natural works at 1x, 2x or 4x, not {scale}x")
    if not 0 <= creativity < CREATIVITY_LEVELS:
        raise ValueError(f"Creativity must be a level from 0 to 8, not {creativity}")
    return CREATIVITY_TIMESTEPS[scale][creativity]


def timestep_index(t: float) -> int:
    """Where `t` is in the transformer's baked tables."""
    for i, baked in enumerate(BAKED_TIMESTEPS):
        if abs(baked - t) <= 1e-6:
            return i
    raise ValueError(f"t = {t} isn't one of the model's baked timesteps")


def creativity_level(fraction: float) -> int:
    """The app's Creativity slider (0..1) as one of the model's nine levels."""
    return int(round(min(max(fraction, 0.0), 1.0) * (CREATIVITY_LEVELS - 1)))


# --- The tile grid and the Hann blend --------------------------------------------------------


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Starts of tiles of `tile` px every `stride` px, the last one flush with the end (upstream's)."""
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


@dataclass(frozen=True)
class TileGrid:
    scale: int
    lq_tile: int  # input pixels a side of each tile
    tops: list[int]  # in the (padded) input
    lefts: list[int]
    padded: tuple[int, int]  # (height, width) of the input after padding a small picture up to one tile

    @property
    def count(self) -> int:
        return len(self.tops) * len(self.lefts)


def tile_grid(h: int, w: int, scale: int) -> TileGrid:
    """The tiles for an h x w picture at `scale`: upstream's grid, with a quarter overlap."""
    lq_tile = TILE // scale
    stride = max(1, int(lq_tile * (1.0 - OVERLAP)))
    ph, pw = max(h, lq_tile), max(w, lq_tile)
    return TileGrid(scale, lq_tile, tile_positions(ph, lq_tile, stride), tile_positions(pw, lq_tile, stride), (ph, pw))


def tile_count(w: int, h: int, scale: int) -> int:
    return tile_grid(h, w, scale).count


def hann_ramp(length: int, start_edge: bool, end_edge: bool) -> np.ndarray:
    """One side of a boundary-aware periodic Hann window: zero at an interior start, a full raised
    cosine across the tile, and held at 1 along a side that is the picture's own edge."""
    weights = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(length, dtype=np.float64) / length)).astype(np.float32)
    if start_edge:
        weights[: length // 2] = 1.0
    if end_edge:
        weights[length // 2 :] = 1.0
    return weights


class HannBlender:
    """Adds tiles row by row into a float buffer and hands back finished rows as uint8.

    Tiles must arrive top row first. Rows no later tile can reach are normalised and written to the
    output as soon as a tile row ends, so only about two tile rows of float32 are ever held (about
    200 MB for an 8K-wide picture) instead of the whole picture.
    """

    def __init__(self, out_h: int, out_w: int):
        self.out = np.empty((out_h, out_w, 3), np.uint8)
        self._lo = 0  # first row held in the buffers
        self._acc = np.zeros((0, out_w, 3), np.float32)
        self._weight = np.zeros((0, out_w, 1), np.float32)

    def add(self, y0: int, x0: int, pixels: np.ndarray, wy: np.ndarray, wx: np.ndarray) -> None:
        """`pixels` (th, tw, 3) float in 0..1 at output (y0, x0), weighted by outer(wy, wx)."""
        th, tw = pixels.shape[:2]
        out_h, out_w = self.out.shape[:2]
        if y0 < self._lo:
            raise ValueError("Tiles must be added top row first")
        if y0 + th > out_h or x0 + tw > out_w:
            raise ValueError("A tile reaches outside the picture")
        need = y0 + th - self._lo
        if need > self._acc.shape[0]:
            extra = need - self._acc.shape[0]
            self._acc = np.concatenate([self._acc, np.zeros((extra, out_w, 3), np.float32)])
            self._weight = np.concatenate([self._weight, np.zeros((extra, out_w, 1), np.float32)])
        weights = np.outer(wy, wx)[..., None]
        rows = slice(y0 - self._lo, y0 - self._lo + th)
        self._acc[rows, x0 : x0 + tw] += pixels * weights
        self._weight[rows, x0 : x0 + tw] += weights

    def flush(self, upto: int) -> None:
        """Rows above `upto` are finished: write them out and stop holding them."""
        upto = min(upto, self.out.shape[0])
        if upto <= self._lo:
            return
        n = upto - self._lo
        weight = self._weight[:n]
        if weight.shape[0] < n or not (weight > 0).all():
            raise ValueError("The tiles don't cover the whole picture.")
        self.out[self._lo : upto] = np.clip(np.rint(self._acc[:n] / weight * 255.0), 0, 255).astype(np.uint8)
        self._acc = self._acc[n:]
        self._weight = self._weight[n:]
        self._lo = upto


def run_tiles(
    rgb: np.ndarray,
    scale: int,
    infer_tile: Callable[[np.ndarray], np.ndarray],
    *,
    progress: ProgressFn,
    cancel: threading.Event,
    label: str = "Natural",
) -> np.ndarray:
    """Upstream's tiled pipeline around one engine's `infer_tile`.

    `infer_tile` gets a (1, 3, TILE, TILE) float32 tile in 0..1 (the input tile after the bicubic
    resize) and returns the model's (TILE, TILE, 3) float32 result in 0..1.
    """
    from upscaler.config import Cancelled

    h, w = rgb.shape[:2]
    grid = tile_grid(h, w, scale)
    padded = _pad_to(rgb, *grid.padded)
    out_h, out_w = grid.padded[0] * scale, grid.padded[1] * scale
    blender = HannBlender(out_h, out_w)
    rows, cols = len(grid.tops), len(grid.lefts)
    done = 0
    for r, top in enumerate(grid.tops):
        wy = hann_ramp(TILE, start_edge=r == 0, end_edge=r == rows - 1)
        for c, left in enumerate(grid.lefts):
            if cancel.is_set():
                raise Cancelled()
            progress(done / grid.count, f"{label}: part {done + 1} of {grid.count}")
            crop = padded[top : top + grid.lq_tile, left : left + grid.lq_tile]
            result = infer_tile(prepare_tile(crop, scale))
            if not np.isfinite(result).all():
                raise NaturalUnavailable(f"{label} gave a broken result for this picture.")
            wx = hann_ramp(TILE, start_edge=c == 0, end_edge=c == cols - 1)
            blender.add(top * scale, left * scale, result, wy, wx)
            done += 1
        blender.flush(grid.tops[r + 1] * scale if r + 1 < rows else out_h)
    progress(1.0, f"{label}: putting the parts together")
    return np.ascontiguousarray(blender.out[: h * scale, : w * scale])


def _pad_to(rgb: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """A picture smaller than one tile, repeated out from its bottom and right edges (upstream's
    replicate padding); the extra is cropped off the result."""
    h, w = rgb.shape[:2]
    if (h, w) == (ph, pw):
        return rgb
    return np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")


def prepare_tile(crop: np.ndarray, scale: int) -> np.ndarray:
    """An input tile as the model sees it: (1, 3, TILE, TILE) float32 in 0..1, enlarged by PyTorch's
    bicubic (Keys, a = -0.75), exactly as the upstream pipeline does it, on the processor."""
    import torch
    import torch.nn.functional as F

    tile = torch.from_numpy(np.array(crop, copy=True)).permute(2, 0, 1)[None].float().div_(255.0)
    if scale != 1:
        tile = F.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False)
    return tile.clamp_(0.0, 1.0).numpy()


# --- The weights -----------------------------------------------------------------------------


def _cached_path(file: WeightFile) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(REPO, file.name, revision=REVISION)
    if not isinstance(found, str):
        return None
    path = Path(found)
    return path if path.is_file() and path.stat().st_size == file.size_bytes else None


def weight_paths() -> tuple[Path, Path] | None:
    """The transformer's and the autoencoder's files, if both are fully downloaded."""
    transformer, vae = _cached_path(TRANSFORMER_FILE), _cached_path(VAE_FILE)
    if transformer is None or vae is None:
        return None
    return transformer, vae


def weights_cached() -> bool:
    return weight_paths() is not None


def missing_download_bytes() -> int:
    return sum(f.size_bytes for f in WEIGHT_FILES if _cached_path(f) is None)


def download_weights(progress: ProgressFn, cancel: threading.Event) -> tuple[Path, Path]:
    """Fetch both weight files into the Hugging Face cache, verify their SHA-256, and return them.

    A file that finished earlier is kept, so an interrupted setup only repeats the unfinished one.
    """
    from huggingface_hub import hf_hub_download

    from upscaler.config import Cancelled
    from upscaler.seedvr2.base import _plain_http_downloads, _progress_bar_class, hub_cache_dir

    _remove_stale_partial_downloads()
    _check_disk_space(hub_cache_dir(), missing_download_bytes())
    done = 0
    for file in WEIGHT_FILES:
        if cancel.is_set():
            raise Cancelled()
        if _cached_path(file) is None:
            report = _byte_reporter(progress, done)
            try:
                with _plain_http_downloads():
                    path = hf_hub_download(
                        REPO, file.name, revision=REVISION, tqdm_class=_progress_bar_class(report, cancel)
                    )
            except Cancelled:
                raise
            except OSError as exc:
                if getattr(exc, "errno", None) == 28:  # ENOSPC
                    raise NaturalUnavailable(_space_message(DOWNLOAD_BYTES)) from exc
                raise NaturalUnavailable(_DOWNLOAD_FAILED) from exc
            except Exception as exc:  # huggingface_hub raises its own HTTP/network error types
                raise NaturalUnavailable(_DOWNLOAD_FAILED) from exc
            _verify(Path(path), file, progress, done + file.size_bytes, cancel)
        done += file.size_bytes
    exclude_from_backups()
    progress(1.0, "Natural is ready.")
    paths = weight_paths()
    if paths is None:
        raise NaturalUnavailable("The Natural download didn't finish. Please try again.")
    return paths


_DOWNLOAD_FAILED = "The Natural download didn't finish. Check the internet connection and try again."


def _space_message(needed: int) -> str:
    return f"There isn't enough free disk space for Natural (it needs about {max(1, round(needed / 1e9))} GB)."


def _check_disk_space(folder: Path, needed: int) -> None:
    import shutil

    from upscaler.seedvr2.base import _existing_parent

    if needed <= 0:
        return
    try:
        free = shutil.disk_usage(_existing_parent(folder)).free
    except OSError:
        return  # can't tell; let the download try, and report a full disk if it happens
    if free < needed + DISK_MARGIN_BYTES:
        raise NaturalUnavailable(_space_message(needed + DISK_MARGIN_BYTES))


def _byte_reporter(progress: ProgressFn, done_before: int) -> Callable[[int], None]:
    def report(file_bytes: int) -> None:
        got = done_before + file_bytes
        progress(min(got / DOWNLOAD_BYTES, 0.999), f"Downloading Natural: {got / 1e9:.1f} of {DOWNLOAD_BYTES / 1e9:.1f} GB")

    return report


def _verify(path: Path, file: WeightFile, progress: ProgressFn, done_after: int, cancel: threading.Event) -> None:
    """Check a downloaded file's SHA-256, removing it if it's damaged (seedvr2.base._verify's rules)."""
    from upscaler.config import Cancelled

    progress(min(done_after / DOWNLOAD_BYTES, 0.999), "Checking the Natural download…")
    can_stop_early = path.is_symlink()
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            if can_stop_early and cancel.is_set():
                path.unlink(missing_ok=True)
                raise Cancelled()
            digest.update(chunk)
    if digest.hexdigest() != file.sha256:
        blob = path.resolve()
        path.unlink(missing_ok=True)
        blob.unlink(missing_ok=True)
        raise NaturalUnavailable("The Natural download was damaged, so it was removed. Please try again.")


def _repo_cache_dir() -> Path:
    from huggingface_hub.file_download import repo_folder_name

    from upscaler.seedvr2.base import hub_cache_dir

    return hub_cache_dir() / repo_folder_name(repo_id=REPO, repo_type="model")


def _remove_stale_partial_downloads() -> None:
    cutoff = time.time() - STALE_PARTIAL_SECONDS
    try:
        partials = list((_repo_cache_dir() / "blobs").glob("*.incomplete"))
    except OSError:
        return
    for partial in partials:
        with contextlib.suppress(OSError):
            if partial.stat().st_mtime < cutoff:
                partial.unlink()


def exclude_from_backups(folder: Path | None = None) -> None:
    """Keep downloaded weights out of Time Machine on a Mac (Upcello does the same for its models):
    Natural's 8 GB by default, or another model's `folder` (Photo-real's 7 GB).

    They can be downloaded again at any time, so backing them up only fills the backup disk. A sticky
    exclusion (`tmutil addexclusion`, no administrator password) stays with the folder. Elsewhere,
    or if it can't be set, nothing happens.
    """
    import subprocess
    import sys

    if sys.platform != "darwin":
        return
    folder = _repo_cache_dir() if folder is None else folder
    if not folder.is_dir():
        return
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(["tmutil", "addexclusion", str(folder)], capture_output=True, timeout=10, check=False)
