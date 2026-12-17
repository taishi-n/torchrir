"""Fractional-delay accumulation for ISM."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import torch
from torch import Tensor

from ...config import ResolvedSimulationConfig
from .diffuse import _diffuse_transition

_FilterConstants = tuple[Tensor, Tensor, Tensor]
_AccumFn = Callable[[Tensor, Tensor, Tensor], None]
_ACCUM_BATCH_COMPILED: dict[tuple[str, torch.dtype, int, int, int], _AccumFn] = {}


def _accumulate_rir_batch(
    rir: Tensor,
    sample: Tensor,
    amplitude: Tensor,
    cfg: ResolvedSimulationConfig,
    *,
    max_taps: int | None = None,
) -> None:
    """Accumulate fractional-delay contributions for all sources/mics."""
    chunk_size = cfg.accumulate_chunk_size
    if max_taps is not None:
        taps_per_image = rir.shape[0] * rir.shape[1] * cfg.frac_delay_length
        chunk_size = min(chunk_size, max(1, max_taps // taps_per_image))
    fn = _get_accumulate_fn(cfg, rir.device, amplitude.dtype, chunk_size)
    return fn(rir, sample, amplitude)


def _accumulate_rir_batch_impl(
    rir: Tensor,
    sample: Tensor,
    amplitude: Tensor,
    *,
    constants: _FilterConstants,
    stop: int,
    fdl: int,
    lut_gran: int,
    chunk_size: int,
) -> None:
    """Implementation for batch accumulation (optionally compiled)."""
    n_src, n_mic, nsample = rir.shape
    # Reserve one bit of headroom for adding signed filter offsets. Put any
    # non-castable center a full filter length before sample zero.
    narrow = sample.device.type == "mps" and nsample + fdl <= 1 << 30
    bound = float(1 << 30) if narrow else float(1 << 63)
    safe_sample = torch.where(torch.abs(sample) < bound, sample, -float(fdl))
    idx0 = torch.floor(safe_sample).to(torch.int32 if narrow else torch.int64)
    frac = safe_sample - idx0.to(sample.dtype)

    n_sm = n_src * n_mic
    idx0 = idx0.view(n_sm, -1)
    frac = frac.view(n_sm, -1)
    amplitude = amplitude.view(n_sm, -1)

    fdl2 = (fdl - 1) // 2

    offsets, first, second = constants
    if narrow:
        offsets = offsets.int()

    rir_rows = rir.view(n_sm, nsample)
    n_img = idx0.shape[1]
    for start in range(0, n_img, chunk_size):
        end = min(start + chunk_size, n_img)
        idx = idx0[:, start:end]
        amp = amplitude[:, start:end]
        frac_m = frac[:, start:end]
        row_offsets = None
        # CPU compaction avoids expanding all taps of paths that cannot
        # contribute. Keep accelerator shapes static and avoid host sync.
        if sample.device.type == "cpu":
            overlap = (idx >= -fdl2) & (idx < stop + fdl2)
            if not overlap.all():
                rows, paths = torch.where(overlap)
                idx = idx[rows, paths]
                amp = amp[rows, paths]
                frac_m = frac_m[rows, paths]
                row_offsets = rows[:, None] * nsample

        if lut_gran:
            position = (1.0 - frac_m) * lut_gran
            lower = torch.floor(position)
            base, slope = first, second
            selected = lower.to(torch.int64).flatten()
            filt = torch.addcmul(
                base.index_select(0, selected),
                slope.index_select(0, selected),
                (position - lower).reshape(-1, 1),
            ).view(*lower.shape, fdl)
        else:
            grid, window = first, second
            filt = torch.sinc(grid - frac_m[..., None]) * window

        contrib = amp[..., None] * filt
        target = idx[..., None] + offsets
        # A fully contained CPU block needs neither clipping nor a per-tap mask.
        if (
            sample.device.type != "cpu"
            or not ((idx >= fdl2) & (idx < stop - fdl2)).all()
        ):
            valid = (target >= 0) & (target < stop)
            contrib = torch.where(valid, contrib, 0.0)
            if narrow:
                # Spread zero writes instead of contending on the two endpoints.
                target.remainder_(nsample)
            else:
                target.clamp_(0, nsample - 1)
        if row_offsets is None:
            rir_rows.scatter_add_(1, target.flatten(1), contrib.flatten(1))
        else:
            target.add_(row_offsets)
            rir_rows.view(-1).scatter_add_(0, target.flatten(), contrib.flatten())


def _get_accumulate_fn(
    cfg: ResolvedSimulationConfig,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int,
) -> _AccumFn:
    """Return an accumulation function with config-bound constants."""
    use_lut = cfg.use_lut and device.type != "mps"
    fdl = cfg.frac_delay_length
    lut_gran = cfg.sinc_lut_granularity if use_lut else 0
    constants = _filter_constants(fdl, lut_gran, device, dtype)
    stop = cfg.nsample
    if device.type == "cpu" and cfg.tdiff is not None:
        start, blend_len = _diffuse_transition(cfg.tdiff, cfg.fs, cfg.nsample)
        stop = min(stop, start + blend_len)

    def _fn(rir: Tensor, sample: Tensor, amplitude: Tensor) -> None:
        _accumulate_rir_batch_impl(
            rir,
            sample,
            amplitude,
            fdl=fdl,
            lut_gran=lut_gran,
            constants=constants,
            stop=stop if device.type == "cpu" else rir.shape[-1],
            chunk_size=chunk_size,
        )

    if device.type not in ("cuda", "mps") or not cfg.use_compile:
        return _fn
    key = (str(device), dtype, fdl, lut_gran, chunk_size)
    compiled = _ACCUM_BATCH_COMPILED.get(key)
    if compiled is None:
        compiled = torch.compile(_fn, dynamic=True)
        _ACCUM_BATCH_COMPILED[key] = compiled
    return compiled


@cache
@torch.inference_mode(False)
def _filter_constants(
    fdl: int, lut_gran: int, device: torch.device, dtype: torch.dtype
) -> _FilterConstants:
    """Create shared constants outside inference mode so autograd can save them."""
    half = (fdl - 1) // 2
    offsets = torch.arange(fdl, device=device, dtype=torch.int64) - half
    window = torch.hann_window(fdl, periodic=False, device=device, dtype=dtype)
    if not lut_gran:
        return offsets, offsets.to(dtype), window

    size = (fdl + 1) * lut_gran + 1
    sinc = torch.sinc(
        torch.linspace(-half - 1, half + 1, size, device=device, dtype=dtype)
    )
    # At integer delays the reversed fractional coordinate equals lut_gran.
    bins = torch.arange(lut_gran + 1, device=device)
    indices = bins[:, None] + (offsets + half) * lut_gran
    values = sinc[indices]
    return offsets, values * window, (sinc[indices + 1] - values) * window
