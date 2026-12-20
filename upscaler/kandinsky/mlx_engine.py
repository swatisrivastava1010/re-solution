"""Natural on Apple Silicon: Kandinsky ImageSR 2.0 in MLX, one overlapping 1,024 px tile at a time.

The transformer is written here, layer for layer after the upstream PyTorch model (diffusers'
Kandinsky 5 layers with the release's baked modulation tables), with the same names, so the
release's safetensors load straight in. The FLUX.1 autoencoder is mflux's (already part of the
app for Photo-real), run in strips at high resolution (mlx_vae) so a tile needs about 3 GB of working
memory instead of 10. The precision follows upstream's BF16 autocast: matrix products in bfloat16,
norms, modulation and residual sums in float32.

Macs under BF16_MIN_GB of memory run the transformer's matrices in 8 bits (MLX's group-wise
quantization), which halves its 7.9 GB; bigger Macs keep the release's exact BF16 weights.
"""

from __future__ import annotations

import functools
import gc
import logging
import math
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from upscaler.hardware import detect_hardware
from upscaler.kandinsky import base, mlx_vae
from upscaler.kandinsky.base import NaturalUnavailable

if TYPE_CHECKING:
    from upscaler.config import ProgressFn

log = logging.getLogger(__name__)

BF16_MIN_GB = 24  # the BF16 transformer (7.9 GB) plus a tile's working memory, with room for other apps
QUANTIZE_BITS = 8
QUANTIZE_GROUP = 64
CACHE_LIMIT_BYTES = 1_000_000_000
# Freed after this long without Natural running, as Photo-real is (seedvr2.mlx_engine).
IDLE_SECONDS = 300
IDLE_SECONDS_SMALL_MAC = 60
SMALL_MAC_GB = 24
_LN_EPS = 1e-5
_RMS_EPS = float(np.finfo(np.float32).eps)  # torch.nn.RMSNorm's default for float32 input


def _modules():
    """The MLX model classes, built on first use so importing this file never needs MLX."""
    import mlx.core as mx
    from mlx import nn

    bf16, f32 = mx.bfloat16, mx.float32

    class RMSNorm(nn.Module):
        def __init__(self, dims: int):
            super().__init__()
            self.weight = mx.ones((dims,), dtype=bf16)

        def __call__(self, x):
            return mx.fast.rms_norm(x.astype(f32), self.weight.astype(f32), _RMS_EPS)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            d = base.MODEL_DIM
            self.to_query = nn.Linear(d, d)
            self.to_key = nn.Linear(d, d)
            self.to_value = nn.Linear(d, d)
            self.query_norm = RMSNorm(base.HEAD_DIM)
            self.key_norm = RMSNorm(base.HEAD_DIM)
            self.out_layer = nn.Linear(d, d)

        def __call__(self, x, cos, sin):
            b, n, _ = x.shape
            heads, hd = base.NUM_HEADS, base.HEAD_DIM
            q = self.to_query(x).reshape(b, n, heads, hd)
            k = self.to_key(x).reshape(b, n, heads, hd)
            v = self.to_value(x).reshape(b, n, heads, hd)
            q = _rotate(self.query_norm(q).astype(bf16), cos, sin)
            k = _rotate(self.key_norm(k).astype(bf16), cos, sin)
            q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(hd))
            return self.out_layer(out.transpose(0, 2, 1, 3).reshape(b, n, heads * hd))

    def _rotate(x, cos, sin):
        """Rotary embedding on adjacent pairs, in float32, as upstream's apply_rotary."""
        pairs = x.astype(f32).reshape(*x.shape[:-1], -1, 2)
        x0, x1 = pairs[..., 0], pairs[..., 1]
        out = mx.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], axis=-1)
        return out.reshape(x.shape).astype(bf16)

    class FeedForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_layer = nn.Linear(base.MODEL_DIM, base.FF_DIM, bias=False)
            self.out_layer = nn.Linear(base.FF_DIM, base.MODEL_DIM, bias=False)

        def __call__(self, x):
            return self.out_layer(nn.gelu(self.in_layer(x)))

    def _modulate(x, shift, scale):
        return (mx.fast.layer_norm(x.astype(f32), None, None, _LN_EPS) * (scale + 1.0) + shift).astype(bf16)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            n = len(base.BAKED_TIMESTEPS)
            self.visual_modulation_table = mx.zeros((n, 6 * base.MODEL_DIM), dtype=bf16)
            self.self_attention = Attention()
            self.feed_forward = FeedForward()
            self.xattn_bias_table = mx.zeros((n, base.MODEL_DIM), dtype=f32)

        def __call__(self, x, index: int, cos, sin):
            d = base.MODEL_DIM
            mod = self.visual_modulation_table[index].astype(f32)
            shift, scale, gate, ff_shift, ff_scale, ff_gate = (mod[i * d : (i + 1) * d] for i in range(6))
            out = self.self_attention(_modulate(x, shift, scale), cos, sin)
            x = (x.astype(f32) + gate * out.astype(f32)).astype(bf16)
            x = (x.astype(f32) + self.xattn_bias_table[index]).astype(bf16)
            out = self.feed_forward(_modulate(x, ff_shift, ff_scale))
            return (x.astype(f32) + ff_gate * out.astype(f32)).astype(bf16)

    class Embeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_layer = nn.Linear(base.PATCH * base.PATCH * base.LATENT_CHANNELS, base.MODEL_DIM)

    class Modulation(nn.Module):
        def __init__(self, count: int):
            super().__init__()
            self.out_layer = nn.Linear(base.TIME_DIM, count * base.MODEL_DIM)

    class OutLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.modulation = Modulation(2)
            self.out_layer = nn.Linear(base.MODEL_DIM, base.PATCH * base.PATCH * base.LATENT_CHANNELS)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual_embeddings = Embeddings()
            self.visual_transformer_blocks = [Block() for _ in range(base.NUM_BLOCKS)]
            self.out_layer = OutLayer()
            self.time_embed_table = mx.zeros((len(base.BAKED_TIMESTEPS), base.TIME_DIM), dtype=f32)
            self._rope: dict[tuple[int, int], tuple[Any, Any]] = {}
            self._compiled: dict[int, list[Any]] = {}  # per timestep: each block, compiled by MLX

        def blocks_for(self, index: int) -> list[Any]:
            """The blocks as MLX-compiled functions for this timestep (about 5% faster: MLX fuses the
            float32 norm, modulation and residual steps), or the plain blocks if compiling fails."""
            if index not in self._compiled:
                try:
                    self._compiled[index] = [
                        mx.compile(functools.partial(block.__call__, index=index))
                        for block in self.visual_transformer_blocks
                    ]
                except Exception:
                    log.warning("Couldn't compile Natural's transformer; running it as it is", exc_info=True)
                    self._compiled[index] = [
                        functools.partial(block.__call__, index=index) for block in self.visual_transformer_blocks
                    ]
            return self._compiled[index]

        def rope(self, h: int, w: int):
            """cos and sin for an h x w token grid: (h*w, 64) float32 (Kandinsky5RoPE3D)."""
            if (h, w) not in self._rope:
                axes = []
                for dims, positions in zip(base.AXES_DIMS, (np.zeros(1), np.arange(h), np.arange(w)), strict=True):
                    half = dims // 2
                    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half).astype(np.float32)
                    axes.append(np.outer(positions.astype(np.float32), freqs))
                t, hh, ww = axes
                grid = np.concatenate(
                    [
                        np.broadcast_to(t[0], (h, w, t.shape[1])),
                        np.broadcast_to(hh[:, None, :], (h, w, hh.shape[1])),
                        np.broadcast_to(ww[None, :, :], (h, w, ww.shape[1])),
                    ],
                    axis=-1,
                ).reshape(h * w, -1)
                self._rope[(h, w)] = (
                    mx.array(np.cos(grid))[None, :, None, :],
                    mx.array(np.sin(grid))[None, :, None, :],
                )
            return self._rope[(h, w)]

        def out_modulation(self, index: int):
            """The output layer's shift and scale: a BF16 product under upstream's autocast."""
            layer = self.out_layer.modulation.out_layer
            silu = nn.silu(self.time_embed_table[index][None])
            mod = (silu.astype(bf16) @ layer.weight.astype(bf16).T + layer.bias.astype(bf16)).astype(f32)[0]
            d = base.MODEL_DIM
            return mod[:d], mod[d:]

        def __call__(self, latent, index: int):
            """The flow prediction for a (1, H, W, 16) latent, as (1, H, W, 16) float32."""
            b, h, w, c = latent.shape
            gh, gw = h // base.PATCH, w // base.PATCH
            x = latent.astype(bf16).reshape(b, gh, base.PATCH, gw, base.PATCH, c).transpose(0, 1, 3, 2, 4, 5)
            x = self.visual_embeddings.in_layer(x.reshape(b, gh * gw, base.PATCH * base.PATCH * c))
            cos, sin = self.rope(gh, gw)
            for block in self.blocks_for(index):
                x = block(x, cos=cos, sin=sin)
            shift, scale = self.out_modulation(index)
            x = self.out_layer.out_layer(_modulate(x, shift, scale))
            x = x.reshape(b, gh, gw, c, base.PATCH, base.PATCH).transpose(0, 1, 4, 2, 5, 3)
            return x.reshape(b, h, w, c).astype(f32)

    return Transformer


class MLXNaturalEngine:
    name = "mlx"

    def __init__(self, *, quantize: bool | None = None, idle_seconds: float | None = None):
        self._quantize = quantize  # None: decided by the Mac's memory
        self._idle_seconds = idle_seconds
        self._transformer: Any = None
        self._vae: Any = None
        self._lock = threading.Lock()
        self._idle_timer: threading.Timer | None = None
        self._runs = 0

    def weights_present(self) -> bool:
        return base.weights_cached()

    def download_weights(self, progress: ProgressFn, cancel: threading.Event) -> None:
        base.download_weights(progress, cancel)

    @property
    def quantized(self) -> bool:
        if self._quantize is not None:
            return self._quantize
        return (detect_hardware().memory_gb or 0) < BF16_MIN_GB

    def upscale(
        self, rgb: np.ndarray, scale: int, *, progress: ProgressFn, cancel: threading.Event, creativity: int = 4
    ) -> np.ndarray:
        if not self.weights_present():
            raise NaturalUnavailable("Natural hasn't been downloaded yet.")
        t = base.timestep(scale, creativity)
        index = base.timestep_index(t)
        with self._lock:
            self._runs += 1
            try:
                self._load(progress)
                return base.run_tiles(
                    rgb, scale, lambda tile: self._infer_tile(tile, t, index), progress=progress, cancel=cancel
                )
            except (NaturalUnavailable, MemoryError):
                raise
            except Exception as exc:
                from upscaler.config import Cancelled

                if isinstance(exc, Cancelled):
                    raise
                if _out_of_memory(exc):
                    self._drop()
                    raise MemoryError("Natural ran out of memory") from exc  # jobs word it for people
                log.warning("Natural stopped partway through", exc_info=True)
                raise NaturalUnavailable("Natural stopped partway through.") from exc
            finally:
                self._free_when_idle()

    def infer_tile(self, tile: np.ndarray, scale: int, creativity: int = 4) -> np.ndarray:
        """One prepared tile through the model (for the quality checks in research/)."""
        t = base.timestep(scale, creativity)
        with self._lock:
            self._load(lambda fraction, message: None)
            return self._infer_tile(tile, t, base.timestep_index(t))

    def _infer_tile(self, tile: np.ndarray, t: float, index: int) -> np.ndarray:
        import mlx.core as mx

        pixels = mx.array(tile).astype(mx.bfloat16) * 2.0 - 1.0
        moments = mlx_vae.encode(self._vae, pixels)
        lq = moments[:, : base.LATENT_CHANNELS].astype(mx.float32) * base.VAE_SCALING_FACTOR
        mx.eval(lq)
        del moments
        prediction = self._transformer(lq.transpose(0, 2, 3, 1), index).transpose(0, 3, 1, 2)
        latent = (lq - t * prediction) / base.VAE_SCALING_FACTOR
        mx.eval(latent)
        decoded = mlx_vae.decode(self._vae, latent.astype(mx.bfloat16))
        image = (mx.clip(decoded.astype(mx.float32), -1.0, 1.0) + 1.0) * 0.5
        result = np.array(image[0].transpose(1, 2, 0))
        mx.clear_cache()
        return result

    def release(self) -> None:
        with self._lock:
            self._drop()

    # --- Loading and freeing ---------------------------------------------------------------

    def _load(self, progress: ProgressFn) -> None:
        if self._transformer is not None:
            return
        progress(0.0, "Starting Natural…")
        try:
            import mlx.core as mx

            mx.set_cache_limit(CACHE_LIMIT_BYTES)
            paths = base.weight_paths()
            if paths is None:
                raise NaturalUnavailable("Natural hasn't been downloaded yet.")
            self._transformer = self._load_transformer(paths[0])
            self._vae = self._load_vae(paths[1])
            base.exclude_from_backups()  # also for a copy downloaded before Re:Solution kept them out
        except NaturalUnavailable:
            self._drop()
            raise
        except ImportError as exc:
            self._drop()
            raise NaturalUnavailable("Natural isn't installed in this copy of the app.") from exc
        except Exception as exc:
            self._drop()
            log.warning("Natural couldn't start", exc_info=True)
            raise NaturalUnavailable("Natural couldn't start on this Mac.") from exc

    def _load_transformer(self, path) -> Any:
        import mlx.core as mx
        from mlx import nn

        model = _modules()()
        weights = mx.load(str(path))
        model.load_weights(list(weights.items()), strict=True)
        del weights
        if self.quantized:
            for block in model.visual_transformer_blocks:
                nn.quantize(block, group_size=QUANTIZE_GROUP, bits=QUANTIZE_BITS, class_predicate=_is_linear)
                mx.eval(block.parameters())  # one block at a time, so the BF16 copies go as we go
        mx.eval(model.parameters())
        return model

    @staticmethod
    def _load_vae(path) -> Any:
        import mlx.core as mx
        from mflux.models.flux.model.flux_vae.vae import VAE
        from mflux.models.flux.weights.flux_weight_mapping import FluxWeightMapping
        from mflux.models.common.weights.mapping.weight_mapper import WeightMapper

        vae = VAE()
        mapped = WeightMapper.apply_mapping(mx.load(str(path)), FluxWeightMapping.get_vae_mapping())
        vae.update(mapped)
        mx.eval(vae.parameters())
        return vae

    def _free_when_idle(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if self._transformer is None:
            return
        delay = self._idle_seconds
        if delay is None:
            delay = IDLE_SECONDS_SMALL_MAC if (detect_hardware().memory_gb or 0) < SMALL_MAC_GB else IDLE_SECONDS
        timer = threading.Timer(delay, self._free_if_still_idle, args=(self._runs,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _free_if_still_idle(self, runs: int) -> None:
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self._runs == runs:
                self._drop()
        finally:
            self._lock.release()

    def _drop(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if self._transformer is None and self._vae is None:
            return
        self._transformer = self._vae = None
        gc.collect()
        try:
            import mlx.core as mx
        except ImportError:
            return
        mx.clear_cache()


def _out_of_memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "metal::malloc" in text or "out of memory" in text


def _is_linear(path: str, module: Any) -> bool:
    from mlx import nn

    return isinstance(module, nn.Linear)
