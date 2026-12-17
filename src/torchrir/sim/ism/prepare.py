"""Prepare and revalidate all geometry in the simulation dtype."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from ...config import ResolvedSimulationConfig
from ...models import DynamicScene, StaticScene
from ...util.orientation import normalize_orientation
from ...util.tensor import as_float_tensor, ensure_dim
from .helpers import _resolve_beta, _validate_beta
from .validate import (
    _validate_pos_shapes,
    _validate_positions_in_room,
    _validate_source_mic_separation,
    _validate_traj_shapes,
)


@dataclass(frozen=True, slots=True, eq=False)
class ISMInputs:
    sources: Tensor
    microphones: Tensor
    source_directions: Tensor | None
    microphone_directions: Tensor | None
    room_size: Tensor
    beta: Tensor


def prepare_ism_inputs(
    scene: StaticScene | DynamicScene, config: ResolvedSimulationConfig
) -> ISMInputs:
    """Canonicalize coordinates as (frames, entities, dimensions)."""

    def move(value: Tensor, name: str) -> Tensor:
        return as_float_tensor(
            value, device=config.device, dtype=config.dtype, name=name
        )

    def directions(value: Tensor | None, pattern: str, name: str) -> Tensor | None:
        if pattern == "omni":
            return None
        if value is None:
            raise ValueError(f"{name} orientation required for non-omni directivity")
        return normalize_orientation(move(value, f"{name} orientation"))

    room_size = ensure_dim(move(scene.room.size, "room size"))
    dim = room_size.numel()
    if isinstance(scene, DynamicScene):
        sources = move(scene.src_traj, "source trajectory")
        mics = move(scene.mic_traj, "microphone trajectory")
        if sources.ndim == 2:
            sources = sources.unsqueeze(1)
        if mics.ndim == 2:
            mics = mics.unsqueeze(1)
        _validate_traj_shapes(sources, mics, dim)
        source_name, mic_name = "src_traj", "mic_traj"
    else:
        sources = move(scene.sources.positions, "source positions")
        mics = move(scene.mics.positions, "microphone positions")
        _validate_pos_shapes(sources, mics, dim)
        source_name, mic_name = "source positions", "microphone positions"

    _validate_positions_in_room(sources, room_size, name=source_name)
    _validate_positions_in_room(mics, room_size, name=mic_name)
    _validate_source_mic_separation(
        sources, mics, min_distance=config.min_source_mic_distance
    )
    if isinstance(scene, StaticScene):
        sources, mics = sources.unsqueeze(0), mics.unsqueeze(0)
    beta = _resolve_beta(
        scene.room, room_size, device=config.device, dtype=config.dtype
    )
    return ISMInputs(
        sources=sources,
        microphones=mics,
        source_directions=directions(
            scene.sources.orientation, scene.sources.directivity, "source"
        ),
        microphone_directions=directions(
            scene.mics.orientation, scene.mics.directivity, "microphone"
        ),
        room_size=room_size,
        beta=_validate_beta(beta, dim),
    )
