"""Private static and dynamic image-source kernels."""

from __future__ import annotations

import torch
from torch import Tensor

from ...config import ResolvedSimulationConfig
from ...models import DynamicScene, StaticScene
from .accumulate import _accumulate_rir_batch
from .contributions import _compute_image_contributions
from .diffuse import _apply_diffuse_tail
from .hpf import apply_rir_hpf
from .images import _iter_image_source_index_chunks, _reflection_coefficients
from .prepare import prepare_ism_inputs


# Base budgets for individual work tensors. A frame/image pair is indivisible.
_MAX_GEOMETRY_PATHS = 1 << 18
_MAX_ACCUMULATION_TAPS = 1 << 21


def _simulate_rir(
    scene: StaticScene | DynamicScene,
    config: ResolvedSimulationConfig,
) -> Tensor:
    """Simulate all frames, using one internal frame for a static scene."""
    room = scene.room
    inputs = prepare_ism_inputs(scene, config)
    time_steps, n_sources, dimension = inputs.sources.shape
    n_microphones = inputs.microphones.shape[1]
    pairs = n_sources * n_microphones
    # Amortize Metal dispatches over larger batches. Most MPS requests use
    # four bytes per tap index (32 MiB at the enlarged budget).
    scale = 4 if config.device.type == "mps" else 1
    max_paths = scale * _MAX_GEOMETRY_PATHS
    max_taps = scale * _MAX_ACCUMULATION_TAPS

    # Validate the requested index range before allocating the output.
    images = _iter_image_source_index_chunks(
        config.max_order,
        dimension,
        device=config.device,
        nb_img=config.nb_img,
        chunk_size=min(config.image_chunk_size, max(1, max_paths // pairs)),
    )
    rirs = torch.zeros(
        (time_steps, n_sources, n_microphones, config.nsample),
        device=config.device,
        dtype=config.dtype,
    )
    max_arrival_sample = (
        rirs.new_full(rirs.shape[:-1], -torch.inf)
        if _needs_pyroom_zero_phase_lengths(config)
        else None
    )

    for image_indices in images:
        reflection_coefficients = _reflection_coefficients(image_indices, inputs.beta)
        frame_step = max(
            1,
            min(
                max_paths // (pairs * len(image_indices)),
                max_taps // (pairs * config.frac_delay_length),
            ),
        )
        for start in range(0, time_steps, frame_step):
            block = slice(start, start + frame_step)
            sample, attenuation = _compute_image_contributions(
                inputs.sources[block],
                inputs.microphones[block],
                inputs.room_size,
                image_indices,
                reflection_coefficients,
                room,
                src_pattern=scene.sources.directivity,
                mic_pattern=scene.mics.directivity,
                src_dirs=inputs.source_directions,
                mic_dir=inputs.microphone_directions,
            )
            if max_arrival_sample is not None:
                max_arrival_sample[block] = torch.maximum(
                    max_arrival_sample[block],
                    torch.amax(sample.detach(), dim=-1),
                )
            _accumulate_rir_batch(
                rirs[block].flatten(0, 1),
                sample.flatten(0, 1),
                attenuation.flatten(0, 1),
                config,
                max_taps=max_taps,
            )

    if isinstance(scene, StaticScene):
        rirs = rirs[0]
        if max_arrival_sample is not None:
            max_arrival_sample = max_arrival_sample[0]
    zero_phase_lengths = (
        _pyroom_zero_phase_lengths(max_arrival_sample, config)
        if max_arrival_sample is not None
        else None
    )
    if config.tdiff is not None:
        rirs = _apply_diffuse_tail(
            rirs,
            inputs.room_size,
            inputs.beta,
            config.tdiff,
            config.tmax,
            fs=room.fs,
            c=room.c,
            seed=config.seed,
        )
    return apply_rir_hpf(
        rirs,
        room.fs,
        config.high_pass,
        zero_phase_lengths=zero_phase_lengths,
    )


def _pyroom_zero_phase_lengths(
    max_arrival_sample: Tensor,
    config: ResolvedSimulationConfig,
) -> Tensor:
    """Return pyroomacoustics-compatible physical-axis RIR lengths."""

    fractional_delay_half = (config.frac_delay_length - 1) // 2
    lengths = torch.ceil(max_arrival_sample) + float(fractional_delay_half) + 2.0
    return torch.clamp(lengths, min=1.0, max=float(config.nsample)).to(torch.int64)


def _needs_pyroom_zero_phase_lengths(config: ResolvedSimulationConfig) -> bool:
    """Return whether simulation must track finite pyroomacoustics RIR horizons."""

    return (
        config.high_pass is not None
        and config.high_pass.phase == "zero_phase"
        and config.tdiff is None
    )


__all__: list[str] = []
