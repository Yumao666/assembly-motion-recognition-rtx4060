import numpy as np
import pytest

from assembly_motion.data.pose import _pose_cache_matches, _pose_cache_signature
from assembly_motion.data.sampling import (
    background_window_candidates,
    centered_window,
    fill_short_pose_gaps,
    timestamps_to_indices,
    uniform_timestamps,
)


def test_background_windows_stay_outside_guarded_actions():
    windows = background_window_candidates(
        10.0, [(3.0, 5.0)], window_s=2.0, guard_s=0.25, stride_s=1.0
    )
    assert windows
    assert all(end <= 2.75 or start >= 5.25 for start, end in windows)
    assert all(end - start == pytest.approx(2.0) for start, end in windows)


def test_uniform_timestamps_use_bin_centers():
    assert np.allclose(uniform_timestamps(0.0, 2.0, 4), [0.25, 0.75, 1.25, 1.75])


def test_timestamp_indices_are_clamped():
    indices = timestamps_to_indices(np.array([-1.0, 0.1, 99.0]), fps=10.0, frame_count=8)
    assert indices.tolist() == [0, 1, 7]


def test_centered_window_keeps_two_seconds_and_clamps_to_video():
    assert centered_window(0.1, 0.5, 10.0, 2.0) == (0.0, 2.0)
    assert centered_window(9.5, 9.9, 10.0, 2.0) == (8.0, 10.0)


def test_only_short_pose_gaps_are_interpolated_and_mask_stays_missing():
    coordinates = np.zeros((8, 1, 1), dtype=np.float32)
    coordinates[0, 0, 0] = 0
    coordinates[3, 0, 0] = 3
    coordinates[7, 0, 0] = 7
    mask = np.array([[1], [0], [0], [1], [0], [0], [0], [1]], dtype=bool)
    filled, observed = fill_short_pose_gaps(coordinates, mask, max_gap=2)
    assert filled[1:3, 0, 0].tolist() == pytest.approx([1.0, 2.0])
    assert filled[4:7, 0, 0].tolist() == [0.0, 0.0, 0.0]
    assert not observed[1, 0]


def test_pose_cache_signature_changes_with_clip_or_sampling_spec(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video-v1")
    row = {"path": str(video), "start_s": "1.0", "end_s": "2.0"}
    first = _pose_cache_signature(row, 60, 2.0)
    assert first != _pose_cache_signature({**row, "start_s": "1.1"}, 60, 2.0)
    assert first != _pose_cache_signature(row, 30, 2.0)
    cache = tmp_path / "pose.npz"
    np.savez_compressed(cache, signature=np.asarray(first), pose=np.zeros(1))
    assert _pose_cache_matches(cache, first)
    assert not _pose_cache_matches(cache, "different")
