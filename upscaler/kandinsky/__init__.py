"""Natural (Kandinsky ImageSR 2.0) engines: MLX on Apple Silicon, PyTorch on NVIDIA."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from upscaler.kandinsky.base import NaturalEngine, NaturalUnavailable

if TYPE_CHECKING:
    from upscaler.hardware import Hardware

__all__ = ["NaturalEngine", "NaturalUnavailable", "get_natural_engine"]


def get_natural_engine(hw: Hardware) -> NaturalEngine | None:
    """The engine for this computer, or None when it has no supported GPU.

    Memory eligibility (16 GB Mac / 16 GB card) is decided by ``hardware.natural_support``.
    """
    if hw.apple_silicon and hw.device == "mps":
        return _engine("mlx")
    if hw.device == "cuda":
        return _engine("torch")
    return None


@functools.cache
def _engine(name: str) -> NaturalEngine:
    # One instance per process, so a loaded model is reused across images and jobs.
    if name == "mlx":
        from upscaler.kandinsky.mlx_engine import MLXNaturalEngine

        return MLXNaturalEngine()
    from upscaler.kandinsky.torch_engine import TorchNaturalEngine

    return TorchNaturalEngine()
