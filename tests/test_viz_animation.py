"""Integration checks for rendered scene animations."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from PIL.GifImagePlugin import GifImageFile
import pytest
import torch

from torchrir.viz.animation import animate_scene_gif, animate_scene_mp4
from torchrir.signal import FrameSchedule


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("annotate", [False, True])
@pytest.mark.parametrize("format_name", ["gif", "mp4"])
def test_render_scene_animation(
    tmp_path: Path, dimension: int, annotate: bool, format_name: str
) -> None:
    if format_name == "mp4" and not all(
        shutil.which(command) for command in ("ffmpeg", "ffprobe")
    ):
        pytest.skip("MP4 rendering requires ffmpeg and ffprobe")
    source = torch.tensor([[[1.0, 1.0, 0.5]], [[2.0, 1.5, 2.0]]])[..., :dimension]
    microphones = torch.tensor([[3.0, 2.0, 1.0]])[:, :dimension]
    path = tmp_path / f"scene.{format_name}"
    render = animate_scene_gif if format_name == "gif" else animate_scene_mp4
    initial_figures = plt.get_fignums()
    try:
        render(
            out_path=path,
            room=[4.0, 3.0, 2.5][:dimension],
            sources=source[0],
            mics=microphones,
            src_traj=source,
            fps=2,
            schedule=FrameSchedule.from_samples([0, 4]),
            fs=8,
            stop_sample=8,
            plot_2d=dimension == 2,
            plot_3d=dimension == 3,
            annotate_sources=annotate,
        )
        assert plt.get_fignums() == initial_figures
        if format_name == "gif":
            with Image.open(path) as gif:
                assert isinstance(gif, GifImageFile)
                assert gif.n_frames == 2
                assert min(gif.size) > 0
                for frame in range(gif.n_frames):
                    gif.seek(frame)
                    gif.load()
        else:
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_frames",
                    "-of",
                    "json",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            stream = json.loads(probe.stdout)["streams"][0]
            assert (stream["width"], stream["height"]) == (1280, 720)
            assert int(stream["nb_frames"]) == 2
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                check=True,
                capture_output=True,
            )
    finally:
        for figure in set(plt.get_fignums()) - set(initial_figures):
            plt.close(figure)


@pytest.mark.parametrize(
    "starts,step,expected",
    [
        ([0, 2, 4, 6], 1, [0, 1, 2, 3]),
        ([0, 1, 6, 7], 1, [0, 1, 1, 2]),
        ([0, 1, 6, 7], 2, [0, 0, 0, 2]),
        ([0, 1, 2, 3], 1, [0, 2, 3, 3]),
    ],
)
def test_animation_uses_sample_schedule_and_output_clock(starts, step, expected):
    from torchrir.viz.animation import _animation_timeline, _build_scene_animation

    trajectory = torch.tensor([[[float(i), 1.0]] for i in range(4)])
    timeline = _animation_timeline(FrameSchedule.from_samples(starts), 8, 8, step, 4.0)
    fig, animation = _build_scene_animation(
        room=[5.0, 4.0],
        sources=trajectory[0],
        mics=[[3.0, 2.0]],
        src_traj=trajectory,
        mic_traj=None,
        timeline=timeline,
        plot_2d=True,
        plot_3d=False,
        annotate_sources=True,
    )
    try:
        assert timeline.fps == 4.0
        for index, source_index in enumerate(expected):
            animation._draw_next_frame(index, blit=False)
            assert fig.axes[0].get_title() == f"t = {index / 4:.2f} s"
            assert fig.axes[0].collections[0].get_offsets().tolist() == [
                [source_index, 1.0]
            ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("dimension", [2, 3])
def test_animation_draws_moving_trails_and_keeps_stationary_labels(dimension):
    from torchrir.viz.animation import _animation_timeline, _build_scene_animation

    sources = torch.tensor(
        [
            [[1.0, 2.0, 1.0], [1.0, 1.0, 1.0]],
            [[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]],
        ]
    )
    microphones = torch.tensor([[[3.0, 2.0, 1.0]], [[3.0, 2.0, 2.0]]])
    timeline = _animation_timeline(FrameSchedule.from_samples([0, 1]), 2, 2, 1, None)
    fig, animation = _build_scene_animation(
        room=[4.0, 3.0, 3.0],
        sources=sources[0],
        mics=microphones[0],
        src_traj=sources,
        mic_traj=microphones,
        timeline=timeline,
        plot_2d=dimension == 2,
        plot_3d=dimension == 3,
        annotate_sources=True,
    )
    try:
        animation._draw_next_frame(0, blit=False)
        animation._draw_next_frame(1, blit=False)
        ax = fig.axes[0]
        assert [label.get_text() for label in ax.texts] == ["S0", "S1"]
        if dimension == 2:
            assert (
                ax.collections[0].get_offsets().tolist() == sources[1, :, :2].tolist()
            )
            assert ax.collections[1].get_offsets().tolist() == [[3.0, 2.0]]
            assert [t.get_position() for t in ax.texts] == [(1.0, 2.0), (2.0, 1.0)]
            assert len(ax.lines) == 1
            assert list(ax.lines[0].get_xdata()) == [1.0, 2.0]
        else:
            assert [t.get_position_3d() for t in ax.texts] == [
                (1.0, 2.0, 1.0),
                (2.0, 1.0, 2.0),
            ]
            assert len(ax.lines) == 2
            assert list(ax.lines[1].get_data_3d()[2]) == [1.0, 2.0]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("format_name", ["gif", "mp4"])
@pytest.mark.parametrize("fps,step,frames", [(None, 1, 4), (None, 2, 2), (1.5, 1, 5)])
def test_animation_preserves_duration(tmp_path, format_name, fps, step, frames):
    if format_name == "mp4" and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    trajectory = torch.tensor([[[float(i), 1.0]] for i in range(4)])
    path = tmp_path / f"timed.{format_name}"
    render = animate_scene_gif if format_name == "gif" else animate_scene_mp4
    render(
        out_path=path,
        room=[5.0, 4.0],
        sources=trajectory[0],
        mics=[[3.0, 2.0]],
        src_traj=trajectory,
        schedule=FrameSchedule.from_samples([0, 3, 6, 9]),
        fs=4,
        stop_sample=12,
        step=step,
        fps=fps,
    )
    if format_name == "gif":
        with Image.open(path) as gif:
            assert isinstance(gif, GifImageFile)
            assert gif.n_frames == frames
            duration_ms = 0
            for index in range(gif.n_frames):
                gif.seek(index)
                duration_ms += gif.info["duration"]
            assert duration_ms == 3000
    else:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        video = json.loads(probe.stdout)["streams"][0]
        assert int(video["nb_frames"]) == frames
        assert float(video["duration"]) == pytest.approx(3.0, abs=0.001)


def test_gif_rounds_cumulative_boundaries(tmp_path):
    path = tmp_path / "fractional.gif"
    trajectory = torch.tensor([[[1.0, 1.0]], [[2.0, 1.0]], [[3.0, 1.0]]])
    animate_scene_gif(
        out_path=path,
        room=[4.0, 3.0],
        sources=trajectory[0],
        mics=[[2.0, 2.0]],
        src_traj=trajectory,
        schedule=FrameSchedule.from_samples([0, 33, 66]),
        fs=100,
        stop_sample=100,
    )
    with Image.open(path) as gif:
        durations = []
        for i in range(3):
            gif.seek(i)
            durations.append(gif.info["duration"])
    assert durations == [330, 340, 330]


@pytest.mark.parametrize("mux_audio", [False, True])
@pytest.mark.parametrize("fps,frames", [(None, 2), (1 / 3, 1), (2, 6)])
def test_mp4_audio_and_video_cover_full_tail(tmp_path, mux_audio, fps, frames):
    import numpy as np
    import soundfile as sf

    if not all(shutil.which(command) for command in ("ffmpeg", "ffprobe")):
        pytest.skip("MP4 rendering requires ffmpeg and ffprobe")
    audio = tmp_path / "mixture.wav"
    t = np.arange(24000) / 8000
    samples = np.stack(
        [0.1 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1
    )
    sf.write(audio, samples, 8000, subtype="FLOAT")
    path = tmp_path / "tail.mp4"
    trajectory = torch.tensor([[[1.0, 1.0]], [[2.0, 1.0]]])
    animate_scene_mp4(
        out_path=path,
        room=[4.0, 3.0],
        sources=trajectory[0],
        mics=[[2.0, 2.0]],
        src_traj=trajectory,
        schedule=FrameSchedule.from_samples([0, 8000]),
        fs=8000,
        stop_sample=24000,
        fps=fps,
        mixture_path=audio,
        mux_audio=mux_audio,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = {
        stream["codec_type"]: stream for stream in json.loads(probe.stdout)["streams"]
    }
    assert set(streams) == ({"audio", "video"} if mux_audio else {"video"})
    assert (streams["video"]["width"], streams["video"]["height"]) == (1280, 720)
    assert int(streams["video"]["nb_frames"]) == frames
    for stream in streams.values():
        assert float(stream["duration"]) == pytest.approx(3.0, abs=0.01)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        check=True,
        capture_output=True,
    )
    if mux_audio:
        assert streams["audio"]["channels"] == 2
        decoded = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "f32le",
                "-",
            ],
            check=True,
            capture_output=True,
        )
        actual = np.frombuffer(decoded.stdout, dtype=np.float32).reshape(-1, 2)
        assert len(actual) >= len(samples), (
            f"Audio truncated: decoded {len(actual)} samples; expected at least "
            f"{len(samples)}"
        )
        actual = actual[: len(samples)]
        for channel in range(2):
            assert np.corrcoef(actual[:, channel], samples[:, channel])[0, 1] > 0.95
            assert (
                np.corrcoef(actual[-8000:, channel], samples[-8000:, channel])[0, 1]
                > 0.95
            )


@pytest.mark.parametrize(
    "updates,error",
    [
        ({"schedule": [0, 1]}, TypeError),
        ({"schedule": FrameSchedule.from_samples([0])}, ValueError),
        ({"stop_sample": 4}, ValueError),
        ({"stop_sample": True}, TypeError),
        ({"fs": 0}, ValueError),
        ({"step": 0}, ValueError),
        ({"step": 1.5}, TypeError),
        ({"fps": float("nan")}, ValueError),
        ({"fps": 0}, ValueError),
        ({"mic_traj": torch.ones(1, 1, 2)}, ValueError),
        (
            {"schedule": FrameSchedule.from_seconds([0.0, 0.5], sample_rate=16)},
            ValueError,
        ),
        ({"fps": 101}, ValueError),
    ],
)
def test_animation_rejects_invalid_timeline_before_creating_figure(
    tmp_path, updates, error
):
    options: dict[str, Any] = dict(
        out_path=tmp_path / "invalid.gif",
        room=[4.0, 3.0],
        sources=[[1.0, 1.0]],
        mics=[[2.0, 2.0]],
        src_traj=torch.tensor([[[1.0, 1.0]], [[2.0, 1.0]]]),
        schedule=FrameSchedule.from_samples([0, 4]),
        fs=8,
        stop_sample=8,
    )
    options.update(updates)
    figures = plt.get_fignums()
    with pytest.raises(error):
        animate_scene_gif(**options)
    assert plt.get_fignums() == figures
    assert not options["out_path"].exists()


def test_mp4_rejects_mismatched_audio_duration(tmp_path):
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "short.wav"
    sf.write(audio, np.zeros((8000, 2)), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="audio duration"):
        animate_scene_mp4(
            out_path=tmp_path / "mismatch.mp4",
            room=[4.0, 3.0],
            sources=[[1.0, 1.0]],
            mics=[[2.0, 2.0]],
            src_traj=torch.ones(2, 1, 2),
            schedule=FrameSchedule.from_samples([0, 8000]),
            fs=8000,
            stop_sample=16000,
            mixture_path=audio,
            mux_audio=True,
        )
    assert not (tmp_path / "mismatch.mp4").exists()
