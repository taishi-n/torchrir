"""Helper routines for ISM simulations."""

from __future__ import annotations

import torch
from torch import Tensor

from ...models import Room
from ...util.acoustics import estimate_beta_from_t60
from ...util.tensor import as_float_tensor


def _resolve_beta(
    room: Room, room_size: Tensor, *, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Resolve reflection coefficients from beta/t60/defaults."""
    if room.beta is not None:
        return as_float_tensor(
            room.beta, device=device, dtype=dtype, name="reflection coefficients"
        )
    if room.t60 is not None:
        return estimate_beta_from_t60(
            room_size,
            room.t60,
            c=room.c,
            device=device,
            dtype=dtype,
        )
    dim = room_size.numel()
    default_faces = 4 if dim == 2 else 6
    return torch.ones((default_faces,), device=device, dtype=dtype)


def _validate_beta(beta: Tensor, dim: int) -> Tensor:
    """Validate beta size against room dimension."""
    expected = 4 if dim == 2 else 6
    if beta.numel() != expected:
        raise ValueError(f"beta must have {expected} elements for {dim}D")
    return beta
