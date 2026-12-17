import pytest
import torch

from torchrir import DynamicScene, MicrophoneArray, Room, Source, StaticScene
from torchrir.config import SimulationConfig, _resolve_simulation_config
from torchrir.sim import simulate
from torchrir.sim.ism.accumulate import _accumulate_rir_batch


def _compute(device: str, cfg: SimulationConfig) -> torch.Tensor:
    room = Room.shoebox(size=[4.0, 3.0, 2.5], fs=16000, beta=[0.9] * 6)
    sources = Source.from_positions([[1.0, 1.2, 1.0]])
    mics = MicrophoneArray.from_positions([[2.5, 2.0, 1.0]])
    scene = StaticScene(room=room, sources=sources, mics=mics)
    result = simulate(scene, cfg.replace(device=device))
    assert result.rirs.device.type == result.config.device.type == device
    return result.rirs.detach().cpu()


def _compute_dynamic(device: str, cfg: SimulationConfig) -> torch.Tensor:
    room = Room.shoebox(size=[4.0, 3.0, 2.5], fs=16000, beta=[0.9] * 6)
    sources = Source.from_positions([[1.0, 1.2, 1.0]])
    steps = 4
    src_traj = sources.positions.unsqueeze(0).repeat(steps, 1, 1)
    mic_start = torch.tensor([2.5, 2.0, 1.0])
    mic_end = torch.tensor([3.0, 2.2, 1.0])
    mic_traj = torch.stack(
        [mic_start + (mic_end - mic_start) * t / (steps - 1) for t in range(steps)],
        dim=0,
    ).unsqueeze(1)
    microphones = MicrophoneArray.from_positions(mic_traj[0])
    scene = DynamicScene(
        room=room,
        sources=sources,
        mics=microphones,
        src_traj=src_traj,
        mic_traj=mic_traj,
    )
    result = simulate(scene, cfg.replace(device=device))
    assert result.rirs.device.type == result.config.device.type == device
    return result.rirs.detach().cpu()


@pytest.fixture(
    params=[
        pytest.param("cuda", marks=pytest.mark.cuda),
        pytest.param("mps", marks=pytest.mark.mps),
    ]
)
def accelerator(request: pytest.FixtureRequest) -> str:
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    return device


@pytest.mark.numerical
@pytest.mark.parametrize("compute", [_compute, _compute_dynamic])
def test_rir_matches_cpu(compute, accelerator: str) -> None:
    cfg = SimulationConfig(max_order=2, tmax=0.05, use_lut=False)
    cpu = compute("cpu", cfg)
    actual = compute(accelerator, cfg)
    rtol, atol = (1e-4, 1e-5) if accelerator == "cuda" else (1e-3, 1e-4)
    torch.testing.assert_close(actual, cpu, rtol=rtol, atol=atol)


@pytest.mark.numerical
def test_accelerator_seeded_diffuse_prefix(accelerator: str) -> None:
    config = SimulationConfig(max_order=2, nsample=18007, tdiff=0.01, seed=7)
    short = _compute(accelerator, config)
    long = _compute(accelerator, config.replace(nsample=35000))
    torch.testing.assert_close(
        short, long[..., : short.shape[-1]], rtol=1e-5, atol=1e-6
    )


@pytest.mark.numerical
@pytest.mark.mps
def test_mps_short_rir_preserves_partial_taps_and_masks_extreme_delays() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    samples = torch.tensor(
        [[[-1.25, 1.75, 8.25, 2**30, 2**32, 1e20, float("inf"), float("nan")]]],
        device="mps",
    )
    config = _resolve_simulation_config(
        SimulationConfig(max_order=0, nsample=8, frac_delay_length=7, device="mps"),
        fs=8000,
        room_dimension=2,
        tensor_values=(samples,),
    )
    actual = samples.new_zeros(1, 1, 8)
    _accumulate_rir_batch(actual, samples, torch.ones_like(samples), config)

    offsets = torch.arange(-3, 4)
    expected = torch.zeros(8)
    for delay in (-1.25, 1.75, 8.25):
        target = int(delay // 1) + offsets
        valid = (target >= 0) & (target < len(expected))
        taps = torch.sinc(target - delay) * torch.hann_window(7, periodic=False)
        expected[target[valid]] += taps[valid]
    torch.testing.assert_close(actual.cpu()[0, 0], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.numerical
def test_directional_gradients_after_inference(accelerator: str) -> None:
    config = SimulationConfig(
        nb_img=(2, 1),
        nsample=137,
        image_chunk_size=7,
        accumulate_chunk_size=4,
        frac_delay_length=17,
        use_lut=accelerator == "cuda",
    )

    def render(device: str) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.tensor(
            [[1.1, 1.2], [1.4, 2.0]], device=device, requires_grad=True
        )
        scene = StaticScene(
            room=Room.shoebox([5.0, 4.0], fs=8000, beta=[0.8] * 4, device=device),
            sources=Source.from_positions(
                positions, orientation=[1.0, 0.0], directivity="cardioid"
            ),
            mics=MicrophoneArray.from_positions(
                [[2.4, 1.3], [2.1, 2.4]],
                orientation=[-1.0, 0.0],
                directivity="cardioid",
                device=device,
            ),
        )
        result = simulate(scene, config.replace(device=device))
        assert result.rirs.device.type == result.config.device.type == device
        return result.rirs, positions

    with torch.inference_mode():
        render(accelerator)
    reference, cpu_positions = render("cpu")
    actual, positions = render(accelerator)
    (expected_grad,) = torch.autograd.grad(reference.square().sum(), cpu_positions)
    (grad,) = torch.autograd.grad(actual.square().sum(), positions)
    assert grad.device.type == accelerator
    torch.testing.assert_close(actual.cpu(), reference, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(grad.cpu(), expected_grad, rtol=1e-3, atol=1e-4)
