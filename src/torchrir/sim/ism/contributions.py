"""Compute image-source contributions for ISM."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..directivity import directivity_gain
from ...models import Room
from ...util.tensor import _scaled_vector_norm
from .images import _image_positions


def _reflected_source_directions(src_dirs: Tensor, n_vec: Tensor) -> Tensor:
    """Mirror source orientations into each image-source coordinate system.

    Mirroring a source across a wall flips the orientation component normal to
    that wall.  The image index parity therefore applies the same sign change
    to the source direction as it does to the source position.
    """
    sign = torch.where((n_vec % 2) == 0, 1.0, -1.0).to(
        device=src_dirs.device, dtype=src_dirs.dtype
    )
    return src_dirs[..., None, :] * sign


def _compute_image_contributions(
    src_traj: Tensor,
    mic_traj: Tensor,
    room_size: Tensor,
    n_vec: Tensor,
    refl: Tensor,
    room: Room,
    *,
    src_pattern: str,
    mic_pattern: str,
    src_dirs: Tensor | None,
    mic_dir: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Compute samples/attenuation for all time steps in batch."""
    img = _image_positions(src_traj, room_size, n_vec)
    vec = mic_traj[:, None, :, None, :] - img[:, :, None, :, :]
    dist, unit = _path_geometry(
        vec, directional=src_pattern != "omni" or mic_pattern != "omni"
    )
    sample = _distances_to_samples(dist, fs=room.fs, c=room.c)
    gain = refl.view(1, 1, 1, -1)
    if src_pattern != "omni":
        assert unit is not None and src_dirs is not None
        reflected = _reflected_source_directions(src_dirs, n_vec)
        cosine = (unit * reflected[None, :, None]).sum(dim=-1)
        gain = gain * directivity_gain(src_pattern, cosine.clamp(-1.0, 1.0))
    if mic_pattern != "omni":
        assert unit is not None and mic_dir is not None
        cosine = -(unit * mic_dir[None, None, :, None]).sum(dim=-1)
        gain = gain * directivity_gain(mic_pattern, cosine.clamp(-1.0, 1.0))
    return sample, _validated_attenuation(gain / dist)


def _path_geometry(vec: Tensor, *, directional: bool) -> tuple[Tensor, Tensor | None]:
    """Use the same scaled displacement for distance and both directivities."""
    if not torch.all(torch.isfinite(vec)):
        raise ValueError(
            "image-source displacement must be representable in the simulation dtype"
        )
    length, scaled, scaled_norm = _scaled_vector_norm(vec, dim=-1)
    if torch.any(torch.isnan(length)) or torch.any(length <= 0):
        raise ValueError("image-source distances must be positive and representable")
    return length.squeeze(-1), scaled / scaled_norm if directional else None


def _distances_to_samples(distance: Tensor, *, fs: float, c: float) -> Tensor:
    """Scale distances by ``fs / c`` without overflowing a temporary ratio."""

    fs_mantissa, fs_exponent = math.frexp(fs)
    c_mantissa, c_exponent = math.frexp(c)
    ratio_mantissa, ratio_adjustment = math.frexp(fs_mantissa / c_mantissa)
    ratio_exponent = fs_exponent - c_exponent + ratio_adjustment

    if ratio_exponent > 0:
        ratio_mantissa *= 2.0
        ratio_exponent -= 1
    sample = distance * ratio_mantissa
    step_limit = 500 if distance.dtype == torch.float64 else 60
    while ratio_exponent != 0:
        step = max(-step_limit, min(step_limit, ratio_exponent))
        sample = sample * math.ldexp(1.0, step)
        ratio_exponent -= step

    if torch.any(torch.isnan(sample)) or torch.any(sample < 0):
        raise ValueError("image-source sample delays must be non-negative real values")
    return torch.clamp(sample, max=torch.finfo(distance.dtype).max)


def _validated_attenuation(attenuation: Tensor) -> Tensor:
    if not torch.all(torch.isfinite(attenuation)):
        raise ValueError(
            "image-source attenuation must be representable in the simulation dtype"
        )
    return attenuation
