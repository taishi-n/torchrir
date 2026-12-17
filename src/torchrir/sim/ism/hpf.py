"""Optional RIR high-pass filtering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor

from ...config import RIRHighPassConfig


# Limit SciPy's float64 intermediates without splitting the time axis.
_MAX_FILTER_SAMPLES = 1 << 20


def _design_hpf_sos(fs: float, config: RIRHighPassConfig) -> np.ndarray:
    try:
        from scipy.signal import iirfilter
    except ImportError as exc:
        raise ImportError(
            "scipy is required when SimulationConfig.high_pass is enabled; "
            "install it with `pip install torchrir[hpf]`"
        ) from exc

    normalized_cutoff = 2.0 * config.cutoff_hz / fs
    if not 0.0 < normalized_cutoff < 1.0:
        raise ValueError("high-pass cutoff_hz must satisfy 0 < cutoff_hz < fs/2")
    return iirfilter(
        config.order,
        Wn=normalized_cutoff,
        rp=config.passband_ripple_db,
        rs=config.stopband_attenuation_db,
        btype="highpass",
        output="sos",
        ftype=config.filter_family,
    )


def _filter_batches(
    shape: torch.Size, lengths: Tensor | None
) -> Iterator[tuple[slice | list[int] | int, int]]:
    """Group equal finite horizons and cap the samples in a filter call."""
    width = shape[-1]
    if lengths is None:
        count = shape[:-1].numel()
        step = max(1, _MAX_FILTER_SAMPLES // width)
        for start in range(0, count, step):
            yield slice(start, start + step), width
        return

    if lengths.shape != shape[:-1]:
        raise ValueError("zero_phase_lengths must match the RIR leading dimensions")
    groups: dict[int, list[int]] = defaultdict(list)
    for row, length in enumerate(lengths.detach().cpu().long().flatten().tolist()):
        if not 1 <= length <= width:
            raise ValueError("zero_phase_lengths must lie within the RIR sample axis")
        groups[length].append(row)

    for length, rows in groups.items():
        if len(rows) == 1:
            yield rows[0], length
            continue
        step = max(1, _MAX_FILTER_SAMPLES // length)
        for start in range(0, len(rows), step):
            stop = min(start + step, len(rows))
            if rows[stop - 1] - rows[start] == stop - start - 1:
                yield slice(rows[start], rows[stop - 1] + 1), length
            else:
                yield rows[start:stop], length


def apply_rir_hpf(
    rir: Tensor,
    fs: float,
    config: RIRHighPassConfig | None,
    *,
    zero_phase_lengths: Tensor | None = None,
) -> Tensor:
    """Apply an explicitly requested IIR high-pass filter to an RIR tensor.

    ``zero_phase_lengths`` selects the finite prefix filtered independently for
    every RIR. Samples after each prefix are zero-filled. The simulator supplies
    pyroomacoustics-compatible natural RIR lengths; direct callers may omit the
    argument to filter the complete final axis.
    """

    if config is None:
        return rir

    try:
        from scipy.signal import sosfilt, sosfiltfilt
    except ImportError as exc:
        raise ImportError(
            "scipy is required when SimulationConfig.high_pass is enabled; "
            "install it with `pip install torchrir[hpf]`"
        ) from exc

    sos = _design_hpf_sos(fs, config)
    causal = config.phase == "causal"
    filter_rows = sosfilt if causal else sosfiltfilt
    lengths = None if causal else zero_phase_lengths
    samples = rir.detach().cpu()
    if samples.dtype != torch.float32:
        samples = samples.double()
    flat = samples.numpy().reshape(-1, rir.shape[-1])
    filtered = np.zeros(flat.shape, dtype=flat.dtype)
    try:
        for rows, length in _filter_batches(rir.shape, lengths):
            block = flat[rows, :length].astype(np.float64, copy=False)
            filtered[rows, :length] = filter_rows(sos, block, axis=-1)
    except ValueError as exc:
        if causal or "padlen" not in str(exc):
            raise
        raise ValueError(
            "RIR sample count is too short for zero-phase high-pass filtering; "
            "increase nsample/tmax, select causal phase, or disable high_pass"
        ) from exc
    return torch.as_tensor(
        filtered.reshape(rir.shape), device=rir.device, dtype=rir.dtype
    )
