"""Render a moving source in an L-shaped room with external single-band ISM RIRs.

Run with uv run --group comparison python examples/pyroomacoustics_dynamic.py
"""

import importlib

import numpy as np
import torch

from torchrir.geometry import linear_trajectory
from torchrir.signal import DynamicConvolver, FrameSchedule

pra = importlib.import_module("pyroomacoustics")
signal = torch.randn(2048, generator=torch.Generator().manual_seed(42))
schedule = FrameSchedule.from_samples([0, 431, 986, 1510])
trajectory = linear_trajectory(
    torch.tensor([2.0, 1.5, 1.5]),
    torch.tensor([3.0, 1.5, 1.5]),
    progress=schedule.normalized_progress(stop_sample=signal.numel()),
)

floor = np.array([[0, 0], [8, 0], [8, 3], [4, 3], [4, 6], [0, 6]], dtype=float)
material = pra.Material(0.36)
room = pra.Room.from_corners(floor.T, fs=16000, max_order=3, materials=material)
room.extrude(3.0, materials=material)
room.set_sound_speed(343.0)
room.add_microphone_array(np.array([[1.0, 1.5, 1.5], [1.1, 1.5, 1.5]]).T)
# Each virtual source represents one position of the same moving source.
for position in trajectory.numpy():
    room.add_source(position)
room.compute_rir()

# For this single-band ISM, remove the fractional-delay filter's group delay.
# Convert room.rir[mic][position] to (frames, microphones, samples).
offset = (pra.constants.get("frac_delay_length") - 1) // 2
length = max(len(h) for channel in room.rir for h in channel) - offset
rirs = torch.zeros(len(trajectory), len(room.rir), length)
for mic, channel in enumerate(room.rir):
    for frame, h in enumerate(channel):
        response = torch.from_numpy(h[offset:])
        rirs[frame, mic, : len(response)] = response

recording = DynamicConvolver(time_reference="emission")(signal, rirs, schedule=schedule)
if __name__ == "__main__":
    print(f"Recorded {recording.shape[1]} samples on {recording.shape[0]} microphones.")
