"""The FLUX.1 autoencoder for Natural on Apple Silicon, run in strips at high resolution.

mflux's autoencoder is exact but runs each layer on the whole 1,024 px tile at once, and MLX's 3x3
convolutions there need a scratch buffer of several GB: about 5 GB to encode a tile and 9.5 GB to
decode it, more than the 8-bit transformer itself. Upcello's fix, done here too: the layers at high
resolution run on horizontal strips of rows, each with the one row of context a 3x3 convolution
needs, and each GroupNorm first gathers its mean and variance over the whole picture (Chan's
parallel algorithm, in float32), so every strip is normalised exactly as the whole would be. The
result matches mflux's own run to rounding, in a fraction of the memory.

The weights and the small layers (the mid block with its attention, at 128 x 128) are mflux's own.
Precision follows mflux: GroupNorm in float32, the rest in bfloat16, except the encoder's last
norm, which stays float32 into its final convolution.
"""

from __future__ import annotations

from typing import Any

STRIP_BYTES = 128 * 2**20  # a convolution's scratch buffer per strip: rows x width x 9 x channels
_MIN_ROWS = 8


def encode(vae: Any, pixels: Any) -> Any:
    """(1, 3, H, W) bfloat16 in -1..1 -> the encoder's (1, 32, H/8, W/8) moments (mean, then logvar)."""
    import mlx.core as mx

    enc = vae.encoder
    x = _conv(pixels.transpose(0, 2, 3, 1), enc.conv_in.conv2d)
    for block in enc.down_blocks:
        for resnet in block.resnets:
            x = _resnet(x, resnet)
        if _sampler(block, "downsamplers") is not None:
            x = _conv(x, _sampler(block, "downsamplers").conv, stride=2)
    x = enc.mid_block(x.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
    x = _conv(x, enc.conv_out.conv2d, norm=enc.conv_norm_out.norm, norm_dtype=mx.float32)
    return x.transpose(0, 3, 1, 2)


def decode(vae: Any, latent: Any) -> Any:
    """(1, 16, h, w) bfloat16 latent (already divided by the scaling factor) -> (1, 3, 8h, 8w) in about -1..1."""
    dec = vae.decoder
    x = dec.mid_block(dec.conv_in(latent)).transpose(0, 2, 3, 1)
    for block in dec.up_blocks:
        for resnet in block.resnets:
            x = _resnet(x, resnet)
        if _sampler(block, "upsamplers") is not None:
            x = _conv(_upsample_nearest(x), _sampler(block, "upsamplers").conv)
    x = _conv(x, dec.conv_out.conv2d, norm=dec.conv_norm_out.norm)
    return x.transpose(0, 3, 1, 2)


def _sampler(block: Any, name: str) -> Any:
    """A block's up- or downsampler, or None for the blocks that have none (the last of each kind)."""
    samplers = block.get(name) if hasattr(block, "get") else getattr(block, name, None)
    return samplers[0] if samplers else None


def _resnet(x: Any, resnet: Any) -> Any:
    """mflux's ResnetBlock2D on an NHWC tensor: norm, SiLU, conv, twice, plus the (projected) input."""
    h = _conv(x, resnet.conv1, norm=resnet.norm1)
    h = _conv(h, resnet.conv2, norm=resnet.norm2)
    skip = x if resnet.conv_shortcut is None else _conv(x, resnet.conv_shortcut)
    return skip + h


def _upsample_nearest(x: Any) -> Any:
    import mlx.core as mx

    b, h, w, c = x.shape
    return mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, h * 2, w * 2, c)


def _conv(x: Any, conv: Any, *, norm: Any = None, norm_dtype: Any = None, stride: int = 1) -> Any:
    """`conv` (an MLX Conv2d: 3x3 with padding 1, 3x3 stride 2 with mflux's bottom/right pad, or 1x1)
    over NHWC `x`, after GroupNorm `norm` and SiLU when given, one strip of output rows at a time."""
    import mlx.core as mx
    from mlx import nn

    weight, bias = conv.weight, getattr(conv, "bias", None)
    k = weight.shape[1]
    b, h, w, c = x.shape
    stats = _group_stats(x, norm.num_groups) if norm is not None else None
    if stride == 2:
        out_h, out_w = h // 2, w // 2  # mflux pads one zero row and column after, then convolves with no padding
    else:
        out_h, out_w = h, w
    rows = max(_MIN_ROWS, STRIP_BYTES // max(1, w * k * k * c * x.itemsize))
    halo = (k - 1) // 2
    strips = []
    for o0 in range(0, out_h, rows):
        o1 = min(o0 + rows, out_h)
        if stride == 2:
            i0, i1 = 2 * o0, min(2 * o1 + 1, h)
            top, bottom, left, right = 0, 2 * o1 + 1 - i1, 0, 1
        else:
            i0, i1 = max(o0 - halo, 0), min(o1 + halo, h)
            top, bottom, left, right = halo - (o0 - i0), halo - (i1 - o1), halo, halo
        piece = x[:, i0:i1]
        if stats is not None:
            piece = _normalize(piece, stats, norm, norm_dtype or mx.bfloat16)
            piece = nn.silu(piece)
        if top or bottom or left or right:
            piece = mx.pad(piece, ((0, 0), (top, bottom), (left, right), (0, 0)))
        out = mx.conv2d(piece, weight, stride=stride)
        if bias is not None:
            out = out + bias
        mx.eval(out)
        strips.append(out)
    result = strips[0] if len(strips) == 1 else mx.concatenate(strips, axis=1)
    mx.eval(result)
    return result


def _group_stats(x: Any, groups: int) -> tuple[Any, Any]:
    """Per-group mean and (biased) variance of NHWC `x` in float32, gathered strip by strip with
    Chan's parallel algorithm, as one pass over the whole tensor would give them."""
    import mlx.core as mx

    b, h, w, c = x.shape
    size = c // groups
    rows = max(_MIN_ROWS, STRIP_BYTES // max(1, w * c * 4))
    count = mean = m2 = None
    for r0 in range(0, h, rows):
        piece = x[:, r0 : r0 + rows].astype(mx.float32).reshape(b, -1, groups, size)
        n = piece.shape[1] * size
        piece_mean = piece.mean(axis=(1, 3))
        piece_m2 = ((piece - piece_mean[:, None, :, None]) ** 2).sum(axis=(1, 3))
        if count is None:
            count, mean, m2 = n, piece_mean, piece_m2
        else:
            total = count + n
            delta = piece_mean - mean
            mean = mean + delta * (n / total)
            m2 = m2 + piece_m2 + delta * delta * (count * n / total)
            count = total
        mx.eval(mean, m2)
    return mean, m2 / count


def _normalize(piece: Any, stats: tuple[Any, Any], norm: Any, dtype: Any) -> Any:
    """GroupNorm of a strip with the whole tensor's statistics, cast to `dtype` as mflux does."""
    import mlx.core as mx

    mean, var = stats
    b, h, w, c = piece.shape
    groups = norm.num_groups
    grouped = piece.astype(mx.float32).reshape(b, h, w, groups, c // groups)
    scaled = (grouped - mean[:, None, None, :, None]) * mx.rsqrt(var + norm.eps)[:, None, None, :, None]
    out = scaled.reshape(b, h, w, c)
    if "weight" in norm:
        out = out * norm.weight + norm.bias
    return out.astype(dtype)
