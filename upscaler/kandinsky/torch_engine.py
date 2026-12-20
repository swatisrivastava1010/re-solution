"""Natural with PyTorch: Kandinsky ImageSR 2.0 on an NVIDIA card (CUDA), or on a Mac's GPU (MPS)
when MLX can't be used.

The transformer is assembled from diffusers' own Kandinsky 5 layers, with the release's baked tables
in place of its zero-text cross-attention and time modulation, the way the upstream
KandinskyImageSRBakedTransformer3DModel does it (MIT licence, Kandinsky Lab). The FLUX.1 autoencoder
is diffusers' AutoencoderKL. It runs under BF16 autocast, as upstream does.
"""

from __future__ import annotations

import gc
import logging
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from upscaler.kandinsky import base
from upscaler.kandinsky.base import NaturalUnavailable

if TYPE_CHECKING:
    import torch

    from upscaler.config import ProgressFn

log = logging.getLogger(__name__)

# Parameters upstream keeps in float32 (_keep_in_fp32_modules): a dotted name with one of these parts.
_FP32_PARTS = {"modulation", "visual_modulation", "time_embed_table", "xattn_bias_table"}

VAE_CONFIG = {  # vae/config.json at base.REVISION: FLUX.1-schnell's autoencoder
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "force_upcast": True,
    "in_channels": 3,
    "latent_channels": 16,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 1024,
    "scaling_factor": base.VAE_SCALING_FACTOR,
    "shift_factor": 0.1159,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


def _modules():
    import torch
    from diffusers.models.transformers.transformer_kandinsky import (
        Kandinsky5Attention,
        Kandinsky5FeedForward,
        Kandinsky5OutLayer,
        Kandinsky5RoPE3D,
        Kandinsky5VisualEmbeddings,
        fractal_flatten,
        fractal_unflatten,
    )
    from torch import nn

    n_steps = len(base.BAKED_TIMESTEPS)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            d = base.MODEL_DIM
            self.register_buffer("visual_modulation_table", torch.zeros(n_steps, 6 * d, dtype=torch.bfloat16))
            self.self_attention_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.self_attention = Kandinsky5Attention(d, base.HEAD_DIM)
            self.feed_forward_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.feed_forward = Kandinsky5FeedForward(d, base.FF_DIM)
            self.register_buffer("xattn_bias_table", torch.zeros(n_steps, d, dtype=torch.float32))

        def forward(self, x, rope, index):
            modulation = self.visual_modulation_table.index_select(0, index).unsqueeze(1)
            attn_params, ff_params = modulation.chunk(2, dim=-1)
            shift, scale, gate = attn_params.chunk(3, dim=-1)
            out = (self.self_attention_norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)
            out = self.self_attention(out, rotary_emb=rope, sparse_params=None)
            x = (x.float() + gate.float() * out.float()).type_as(x)
            x = (x.float() + self.xattn_bias_table.index_select(0, index).unsqueeze(1)).type_as(x)
            shift, scale, gate = ff_params.chunk(3, dim=-1)
            out = (self.feed_forward_norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)
            out = self.feed_forward(out)
            return (x.float() + gate.float() * out.float()).type_as(x)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            patch = (1, base.PATCH, base.PATCH)
            self.patch = patch
            self.visual_embeddings = Kandinsky5VisualEmbeddings(base.LATENT_CHANNELS, base.MODEL_DIM, patch)
            self.visual_rope_embeddings = Kandinsky5RoPE3D(base.AXES_DIMS)
            self.visual_transformer_blocks = nn.ModuleList(Block() for _ in range(base.NUM_BLOCKS))
            self.out_layer = Kandinsky5OutLayer(base.MODEL_DIM, base.TIME_DIM, base.LATENT_CHANNELS, patch)
            self.register_buffer("time_embed_table", torch.zeros(n_steps, base.TIME_DIM, dtype=torch.float32))

        def forward(self, latent, index):
            """The flow prediction for a (1, 1, H, W, 16) BF16 latent, as (1, 1, H, W, 16)."""
            device = latent.device
            time_embed = self.time_embed_table.index_select(0, index)
            x = self.visual_embeddings(latent)
            shape = x.shape[:-1]
            positions = (
                torch.arange(1, device=device),
                torch.arange(shape[2], device=device),
                torch.arange(shape[3], device=device),
            )
            rope = self.visual_rope_embeddings(shape, positions, (1.0, 1.0, 1.0))
            x, rope = fractal_flatten(x, rope, shape, block_mask=False)
            for block in self.visual_transformer_blocks:
                x = block(x, rope, index)
            x = fractal_unflatten(x, shape, block_mask=False)
            return self.out_layer(x, None, time_embed)

    return Transformer


def load_transformer(path, device: str) -> Any:
    import torch
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = _modules()()
    state = load_file(str(path))
    for name, tensor in state.items():
        keep_fp32 = bool(_FP32_PARTS.intersection(name.split(".")))
        state[name] = tensor.to(torch.float32 if keep_fp32 else torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # The rotary tables are made, not loaded: build them for real now that the weights are in place.
    rope = model.visual_rope_embeddings
    fresh = type(rope)(base.AXES_DIMS)
    for name, buffer in fresh.named_buffers():
        setattr(rope, name, buffer)
    return model.to(device).eval()


def load_vae(path, device: str) -> Any:
    import torch
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file

    vae = AutoencoderKL.from_config(VAE_CONFIG)
    vae.load_state_dict(load_file(str(path)), strict=True)
    return vae.to(device=device, dtype=torch.bfloat16).eval()


class TorchNaturalEngine:
    name = "torch"

    def __init__(self, device: str | None = None):
        self._device = device
        self._transformer: Any = None
        self._vae: Any = None
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        if self._device is None:
            from upscaler.hardware import detect_hardware

            self._device = detect_hardware().device
        return self._device

    def weights_present(self) -> bool:
        return base.weights_cached()

    def download_weights(self, progress: ProgressFn, cancel: threading.Event) -> None:
        base.download_weights(progress, cancel)

    def upscale(
        self, rgb: np.ndarray, scale: int, *, progress: ProgressFn, cancel: threading.Event, creativity: int = 4
    ) -> np.ndarray:
        if not self.weights_present():
            raise NaturalUnavailable("Natural hasn't been downloaded yet.")
        t = base.timestep(scale, creativity)
        with self._lock:
            try:
                self._load(progress)
                index = self._index(t)
                return base.run_tiles(
                    rgb, scale, lambda tile: self._infer_tile(tile, t, index), progress=progress, cancel=cancel
                )
            except NaturalUnavailable:
                raise
            except Exception as exc:
                from upscaler.config import Cancelled

                if isinstance(exc, Cancelled):
                    raise
                if _out_of_memory(exc):
                    self._drop()
                    raise NaturalUnavailable("Natural ran out of graphics memory on this picture.") from exc
                log.warning("Natural stopped partway through", exc_info=True)
                raise NaturalUnavailable("Natural stopped partway through.") from exc

    def infer_tile(self, tile: np.ndarray, scale: int, creativity: int = 4) -> np.ndarray:
        """One prepared tile through the model (for the quality checks in research/)."""
        t = base.timestep(scale, creativity)
        with self._lock:
            self._load(lambda fraction, message: None)
            return self._infer_tile(tile, t, self._index(t))

    def _index(self, t: float) -> torch.Tensor:
        import torch

        return torch.tensor([base.timestep_index(t)], device=self.device)

    def _infer_tile(self, tile: np.ndarray, t: float, index: torch.Tensor) -> np.ndarray:
        import torch

        device = self.device
        with torch.inference_mode():
            pixels = torch.from_numpy(tile).to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0
            lq = self._vae.encode(pixels).latent_dist.mode().float() * base.VAE_SCALING_FACTOR
            latent = lq.permute(0, 2, 3, 1).unsqueeze(1)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                prediction = self._transformer(latent.to(torch.bfloat16), index)
            prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
            latent = (lq - t * prediction) / base.VAE_SCALING_FACTOR
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                decoded = self._vae.decode(latent.to(torch.bfloat16)).sample
            image = (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5
            return image[0].permute(1, 2, 0).cpu().numpy()

    def release(self) -> None:
        with self._lock:
            self._drop()

    def _load(self, progress: ProgressFn) -> None:
        if self._transformer is not None:
            return
        progress(0.0, "Starting Natural…")
        paths = base.weight_paths()
        if paths is None:
            raise NaturalUnavailable("Natural hasn't been downloaded yet.")
        try:
            self._transformer = load_transformer(paths[0], self.device)
            self._vae = load_vae(paths[1], self.device)
            base.exclude_from_backups()
        except ImportError as exc:
            self._drop()
            raise NaturalUnavailable("Natural isn't installed in this copy of the app.") from exc
        except Exception as exc:
            self._drop()
            if _out_of_memory(exc):
                raise NaturalUnavailable("This computer doesn't have enough graphics memory for Natural.") from exc
            log.warning("Natural couldn't start", exc_info=True)
            raise NaturalUnavailable("Natural couldn't start on this computer.") from exc

    def _drop(self) -> None:
        if self._transformer is None and self._vae is None:
            return
        self._transformer = self._vae = None
        gc.collect()
        import torch

        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()


def _out_of_memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or type(exc).__name__ == "OutOfMemoryError"
