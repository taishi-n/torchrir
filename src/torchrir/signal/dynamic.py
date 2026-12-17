"""Piecewise time-varying RIR convolution."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from ..models import DynamicScene, RIRResult
from ..models.schedule import FrameSchedule, _validate_frame_starts
from ..models.scene import _validate_dynamic_time_reference
from .internal import (
    _ensure_dynamic_rirs,
    _ensure_signal,
    _fft_convolve_sources,
    _fft_work_dtype,
    _validate_convolution_dtypes,
)


TimeReference = Literal["emission", "observation"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DynamicConvolver:
    """Convolve signals with piecewise time-varying RIRs.

    ``time_reference="emission"`` selects an RIR frame from the input sample's
    emission time. It models moving sources observed by fixed microphones.
    ``time_reference="observation"`` selects one RIR frame from each output
    sample's observation time. It models fixed sources observed by moving
    microphones.

    Frame segmentation is independent of this physical convention and is
    supplied to each [convolve][torchrir.signal.DynamicConvolver.convolve]
    call as a [FrameSchedule][torchrir.signal.FrameSchedule]. A dynamic
    [RIRResult][torchrir.models.RIRResult] whose dynamic scene contains a frame
    schedule supplies it directly; passing another schedule in that case is
    rejected.

    Attributes:
        time_reference: ``"emission"`` or ``"observation"``. There is no
            implicit default because choosing the wrong reference changes the
            physical model.
    """

    time_reference: TimeReference

    def __post_init__(self) -> None:
        if self.time_reference not in ("emission", "observation"):
            raise ValueError("time_reference must be 'emission' or 'observation'")

    def __call__(
        self,
        signal: Tensor,
        rirs: Tensor | RIRResult,
        *,
        schedule: FrameSchedule | None = None,
    ) -> Tensor:
        return self.convolve(signal, rirs, schedule=schedule)

    def convolve(
        self,
        signal: Tensor,
        rirs: Tensor | RIRResult,
        *,
        schedule: FrameSchedule | None = None,
    ) -> Tensor:
        """Convolve dry signals with a dynamic RIR sequence.

        Args:
            signal: Dry signal with shape ``(samples,)`` or
                ``(n_sources, samples)``.
            rirs: Dynamic RIR tensor with shape ``(frames, rir_samples)``,
                ``(frames, n_microphones, rir_samples)`` for one source, or
                ``(frames, n_sources, n_microphones, rir_samples)``. A dynamic
                [RIRResult][torchrir.models.RIRResult] may be passed instead.
            schedule: One start sample per RIR frame. It is required for a raw
                tensor and for an ``RIRResult`` without a frame schedule. It
                must be omitted when the result's scene already contains one.

        Returns:
            Tensor with shape ``(n_microphones, output_samples)``, where
            ``output_samples = signal_samples + rir_samples - 1``. The output
            keeps the input signal's dtype and device, including for one
            microphone.
        """

        if schedule is not None and not isinstance(schedule, FrameSchedule):
            raise TypeError("schedule must be a FrameSchedule")

        if isinstance(rirs, RIRResult):
            rirs.validate()
            if not isinstance(rirs.scene, DynamicScene):
                raise ValueError("DynamicConvolver requires a dynamic RIRResult")
            _validate_dynamic_time_reference(
                rirs.scene,
                time_reference=self.time_reference,
            )
            if rirs.scene.schedule is not None:
                if schedule is not None:
                    raise ValueError(
                        "schedule must be omitted when DynamicScene contains a schedule"
                    )
                schedule = rirs.scene.schedule
            elif schedule is None:
                raise ValueError(
                    "schedule is required when RIRResult has no frame schedule"
                )
            rirs_tensor = rirs.rirs
            if (
                schedule.conversion_sample_rate is not None
                and schedule.conversion_sample_rate != float(rirs.scene.room.fs)
            ):
                raise ValueError(
                    "schedule seconds-conversion sample rate "
                    f"{schedule.conversion_sample_rate:g} conflicts with "
                    f"RIR sample rate {float(rirs.scene.room.fs):g}"
                )
        else:
            if schedule is None:
                raise ValueError("schedule is required for raw dynamic RIR tensors")
            rirs_tensor = rirs

        signal_tensor = _ensure_signal(signal)
        rirs_tensor = _ensure_dynamic_rirs(rirs_tensor, signal_tensor)
        _validate_dynamic_inputs(signal_tensor, rirs_tensor)
        starts = _validate_schedule_for_convolution(
            schedule,
            frame_count=int(rirs_tensor.shape[0]),
            signal_samples=int(signal_tensor.shape[1]),
            rir_samples=int(rirs_tensor.shape[-1]),
            time_reference=self.time_reference,
        )

        return _convolve_frames(
            signal_tensor,
            rirs_tensor,
            starts=starts,
            time_reference=self.time_reference,
        )


def _convolve_frames(
    signal: Tensor, rirs: Tensor, *, starts: Tensor, time_reference: TimeReference
) -> Tensor:
    """Use overlap-add at emission time and overlap-save at observation time."""
    dry_sources, n_samples = signal.shape
    _, _, n_mic, rir_len = rirs.shape
    out_len = n_samples + rir_len - 1
    emission = time_reference == "emission"
    boundaries = [*starts.tolist(), n_samples if emission else out_len]
    history = 0 if emission else rir_len - 1
    out = torch.zeros(
        (n_mic, out_len), dtype=_fft_work_dtype(signal.dtype), device=signal.device
    )
    for first, stop, fft_len in _frame_batches(boundaries, rir_len=rir_len):
        segments = out.new_zeros((stop - first, dry_sources, fft_len))
        for j, i in enumerate(range(first, stop)):
            base = boundaries[i] - history
            start = max(0, base)
            end = min(n_samples, boundaries[i + 1])
            segments[j, :, start - base : end - base] = signal[:, start:end]

        blocks = _fft_convolve_sources(segments, rirs[first:stop], fft_length=fft_len)
        for j, i in enumerate(range(first, stop)):
            start, end = boundaries[i], boundaries[i + 1]
            if emission:
                # Every dry interval emits its own full tail.
                end += rir_len - 1
                out[:, start:end] += blocks[j, :, : end - start]
            else:
                # Discard the prefix subject to circular aliasing.
                out[:, start:end] = blocks[j, :, history : history + end - start]
    return out.to(dtype=signal.dtype)


def _frame_batches(
    boundaries: list[int], *, rir_len: int, max_frames: int = 8
) -> Iterator[tuple[int, int, int]]:
    """Group adjacent intervals requiring the same power-of-two FFT size."""
    first = 0
    fft_length = 0
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        required = 1 << (end - start + rir_len - 2).bit_length()
        if i > first and (required != fft_length or i - first == max_frames):
            yield first, i, fft_length
            first = i
        fft_length = required
    yield first, len(boundaries) - 1, fft_length


def _validate_schedule_for_convolution(
    schedule: FrameSchedule | None,
    *,
    frame_count: int,
    signal_samples: int,
    rir_samples: int,
    time_reference: TimeReference,
) -> Tensor:
    assert schedule is not None
    starts = schedule.starts
    _validate_frame_starts(starts)
    if starts.numel() != frame_count:
        raise ValueError(
            f"schedule has {starts.numel()} frames, but rirs has {frame_count}"
        )
    endpoint = (
        signal_samples
        if time_reference == "emission"
        else signal_samples + rir_samples - 1
    )
    if starts[-1].item() >= endpoint:
        timeline = "input" if time_reference == "emission" else "output"
        raise ValueError(
            f"last frame start must be before the {timeline} timeline endpoint "
            f"({endpoint})"
        )
    return starts


def _validate_dynamic_inputs(signal: Tensor, rirs: Tensor) -> None:
    if signal.numel() == 0 or signal.shape[-1] == 0:
        raise ValueError("signal must contain at least one sample")
    if rirs.shape[0] == 0 or rirs.shape[-1] == 0:
        raise ValueError("rirs must contain at least one frame and one sample")
    if rirs.shape[1] == 0 or rirs.shape[2] == 0:
        raise ValueError("rirs must contain at least one source and microphone")
    _validate_convolution_dtypes(signal, rirs)
    if signal.device != rirs.device:
        raise ValueError("signal and rirs must be on the same device")
    if signal.dtype != rirs.dtype:
        raise ValueError("signal and rirs must use the same dtype")
    n_src = int(rirs.shape[1])
    if signal.shape[0] not in (1, n_src):
        raise ValueError(f"signal has {signal.shape[0]} sources but rirs has {n_src}")
