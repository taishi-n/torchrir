"""Operation and memory bounds for image-source accumulation."""

from typing import Any

import pytest
import torch

from torchrir import DynamicScene, MicrophoneArray, Room, Source
from torchrir.config import SimulationConfig, _resolve_simulation_config
from torchrir.sim import simulate
from torchrir.sim.ism import api
from torchrir.sim.ism.accumulate import _accumulate_rir_batch


@pytest.fixture
def tap_counts(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts: list[int] = []
    scatter = torch.Tensor.scatter_add_

    def counted(
        rir: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        src: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        counts.append(index.numel())
        return scatter(rir, dim, index, src, **kwargs)

    monkeypatch.setattr(torch.Tensor, "scatter_add_", counted)
    return counts


@pytest.mark.unit
@pytest.mark.parametrize("tdiff", [None, 0.010])
@pytest.mark.parametrize("use_lut", [False, True])
def test_cpu_accumulation_skips_only_wholly_late_paths(
    tap_counts: list[int],
    tdiff: float | None,
    use_lut: bool,
) -> None:
    # At 8 kHz the diffuse handoff and its 5 ms blend occupy 80 + 40 samples.
    stop = 256 if tdiff is None else 120
    samples = torch.tensor(
        [[[stop + 1.25, stop + 3.0, 500.0], [stop + 4.25, 1.5, 600.0]]]
    )
    config = _resolve_simulation_config(
        SimulationConfig(
            max_order=0, nsample=256, tdiff=tdiff, frac_delay_length=7, use_lut=use_lut
        ),
        fs=8000,
        room_dimension=3,
        tensor_values=(samples,),
    )
    rir = torch.zeros(1, 2, 256)
    _accumulate_rir_batch(rir, samples, torch.ones_like(samples), config)
    assert rir[0, 0, stop - 1] != 0
    assert rir[0, 1, 1] != 0
    assert sum(tap_counts) <= 2 * 7


@pytest.mark.numerical
@pytest.mark.parametrize("use_lut", [False, True])
def test_wholly_late_paths_have_zero_gradients(use_lut: bool) -> None:
    samples = torch.tensor([[[300.5, 600.25]]], requires_grad=True)
    amplitudes = torch.ones_like(samples, requires_grad=True)
    config = _resolve_simulation_config(
        SimulationConfig(max_order=0, nsample=128, use_lut=use_lut),
        fs=8000,
        room_dimension=3,
        tensor_values=(samples,),
    )
    rir = torch.zeros(1, 1, 128)
    _accumulate_rir_batch(rir, samples, amplitudes, config)
    assert not torch.count_nonzero(rir)
    for grad in torch.autograd.grad(rir.sum(), (samples, amplitudes)):
        assert not torch.count_nonzero(grad)


@pytest.mark.numerical
def test_frame_and_image_splits_bound_work_and_preserve_gradients(
    tap_counts: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    room = Room.shoebox([4.0, 3.0], fs=8000, beta=[0.7] * 4)
    src = torch.tensor([[[1.0 + i / 20, 1.1]] for i in range(7)], requires_grad=True)
    mics = MicrophoneArray.from_positions([[2.0, 1.0], [2.4, 2.5]])
    scene = DynamicScene(
        room=room,
        sources=Source.from_positions(src[0]),
        mics=mics,
        src_traj=src,
        mic_traj=mics.positions.expand(7, -1, -1),
    )
    config = SimulationConfig(nsample=512, max_order=2, frac_delay_length=9)
    reference = simulate(scene, config).rirs
    (gradient,) = torch.autograd.grad(reference.square().sum(), src)
    tap_counts.clear()
    # Thirteen images per frame. Force incomplete final batches in both axes.
    monkeypatch.setattr(api, "_MAX_GEOMETRY_PATHS", 3 * 2 * 13)
    monkeypatch.setattr(api, "_MAX_ACCUMULATION_TAPS", 3 * 2 * 5 * 9)
    actual = simulate(scene, config).rirs
    assert max(tap_counts) <= 3 * 2 * 5 * 9
    assert sum(tap_counts) == 7 * 2 * 13 * 9
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    (actual_gradient,) = torch.autograd.grad(actual.square().sum(), src)
    torch.testing.assert_close(actual_gradient, gradient)
