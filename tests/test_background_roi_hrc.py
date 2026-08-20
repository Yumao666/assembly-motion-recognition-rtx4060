from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from assembly_motion.checkpoint import validate_checkpoint_compatibility
from assembly_motion.config import load_yaml
from assembly_motion.data.dataset import VideoClipDataset
from assembly_motion.data.io import SEGMENT_FIELDS, SPLIT_FIELDS, VIDEO_FIELDS, VideoInfo, write_csv
from assembly_motion.data.preprocess import (
    _matches_transcode_spec,
    _stratified_background_sample,
    build_clip_index,
)
from assembly_motion.data.transforms import crop_workzone_frames, validate_workzone_roi
from assembly_motion.data.workzone import (
    _read_frame_at_time,
    _select_video_frame,
    calibrate_workzone,
    normalized_roi_from_pixels,
)
from assembly_motion.hrc import (
    ActionEventEmitter,
    HRCWorkflowCoordinator,
    events_from_segments,
    simulate_robot,
    write_events,
)

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = [
    "pick_part",
    "align_and_join_part",
    "route_flexible_part",
    "place_part",
    "confirm_ready",
]


def _metadata(tmp_path: Path, explicit_background: bool = False):
    videos, segments, splits = [], [], []
    for split_index, split in enumerate(("train", "val", "test")):
        video_id, subject = f"v_{split}", f"S{split_index + 1:03d}"
        video = tmp_path / f"{video_id}.mp4"
        video.write_bytes(b"placeholder")
        videos.append(
            {
                "video_id": video_id,
                "path": str(video),
                "subject_id": subject,
                "session_id": "session",
                "take_id": "take01",
                "camera_id": "cam01",
                "view": "front45",
                "lighting": "normal",
                "occlusion": "none",
                "fps": 30,
                "width": 1920,
                "height": 1080,
                "duration_s": 16,
                "sha256": "",
            }
        )
        splits.append({"subject_id": subject, "split": split})
        if explicit_background:
            segments.append(
                {
                    "video_id": video_id,
                    "start_s": 0.0,
                    "end_s": 2.5,
                    "label": "background",
                    "hand": "none",
                    "object": "none",
                    "tool": "none",
                    "quality": "ok",
                }
            )
        for index, label in enumerate(ACTIONS):
            start = 3.0 + index * 1.5
            segments.append(
                {
                    "video_id": video_id,
                    "start_s": start,
                    "end_s": start + 1.0,
                    "label": label,
                    "hand": "unspecified",
                    "object": "demo",
                    "tool": "none",
                    "quality": "ok",
                }
            )
    videos_csv, segments_csv, splits_csv = (
        tmp_path / "videos.csv",
        tmp_path / "segments.csv",
        tmp_path / "splits.csv",
    )
    write_csv(videos_csv, videos, VIDEO_FIELDS)
    write_csv(segments_csv, segments, SEGMENT_FIELDS)
    write_csv(splits_csv, splits, SPLIT_FIELDS)
    return videos_csv, segments_csv, splits_csv


def test_background_sampling_is_deterministic_and_capped(tmp_path: Path, monkeypatch):
    videos_csv, segments_csv, splits_csv = _metadata(tmp_path)
    monkeypatch.setattr(
        "assembly_motion.data.preprocess.probe_video",
        lambda _path: VideoInfo(30.0, 1920, 1080, 16.0, 480, "h264"),
    )
    outputs = []
    for name in ("clips_a.csv", "clips_b.csv"):
        rows = build_clip_index(
            videos_csv,
            segments_csv,
            splits_csv,
            ROOT / "configs" / "labels.yaml",
            tmp_path / name,
            tmp_path,
            background_candidates_csv=tmp_path / f"background_{name}",
            transcode=False,
            seed=7,
        )
        outputs.append(rows)
    assert outputs[0] == outputs[1]
    for split in ("train", "val", "test"):
        background = [row for row in outputs[0] if row["split"] == split and row["label"] == "background"]
        assert len(background) == 1
        assert background[0]["sample_source"] == "auto_background"
    with (tmp_path / "background_clips_a.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        inventory = list(csv.DictReader(handle))
    assert inventory
    assert {row["selected"] for row in inventory} == {"true", "false"}
    assert {row["gap_type"] for row in inventory} >= {"video_start", "video_end"}


def test_explicit_background_is_selected_before_automatic_candidates(
    tmp_path: Path, monkeypatch
):
    videos_csv, segments_csv, splits_csv = _metadata(tmp_path, explicit_background=True)
    monkeypatch.setattr(
        "assembly_motion.data.preprocess.probe_video",
        lambda _path: VideoInfo(30.0, 1920, 1080, 16.0, 480, "h264"),
    )
    rows = build_clip_index(
        videos_csv,
        segments_csv,
        splits_csv,
        ROOT / "configs" / "labels.yaml",
        tmp_path / "clips.csv",
        tmp_path,
        transcode=False,
        seed=7,
    )
    for split in ("train", "val", "test"):
        background = [
            row for row in rows if row["split"] == split and row["label"] == "background"
        ]
        assert len(background) == 1
        assert background[0]["sample_source"] == "explicit_background"


def test_background_sampling_does_not_apply_action_jitter_or_speed():
    dataset = object.__new__(VideoClipDataset)
    dataset.split = "train"
    dataset.window_s = 2.0
    dataset.temporal_jitter_s = 0.2
    dataset.augmentation = {"speed_range": [0.8, 1.2]}
    dataset.video_durations = {"video.mp4": 20.0}
    row = {
        "path": "video.mp4",
        "start_s": "5.0",
        "end_s": "7.0",
        "label": "background",
    }
    assert dataset._sample_interval(row) == pytest.approx((5.0, 7.0))


def test_stratified_background_alternates_videos_before_gaps():
    import random

    candidates = []
    for video_id in ("video_a", "video_b"):
        for index in range(10):
            candidates.append(
                {
                    "candidate_id": f"{video_id}_{index}",
                    "video_id": video_id,
                    "gap_id": f"gap_{index}",
                    "sample_source": "auto_background",
                }
            )
    selected = _stratified_background_sample(candidates, 6, random.Random(42))
    assert [item["video_id"] for item in selected].count("video_a") == 3
    assert [item["video_id"] for item in selected].count("video_b") == 3


def test_transcoded_derivative_must_match_full_video_spec():
    assert _matches_transcode_spec(
        VideoInfo(30.0, 1920, 1080, 300, 10.0, "h264"), 30, 1920, 1080
    )
    assert not _matches_transcode_spec(
        VideoInfo(30.0, 1280, 720, 300, 10.0, "h264"), 30, 1920, 1080
    )
    assert not _matches_transcode_spec(
        VideoInfo(60.0, 1920, 1080, 600, 10.0, "h264"), 30, 1920, 1080
    )
    assert not _matches_transcode_spec(
        VideoInfo(30.0, 1920, 1080, 300, 10.0, "mpeg4"), 30, 1920, 1080
    )


def test_workzone_crop_and_pixel_normalization():
    frame = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
    roi = normalized_roi_from_pixels((2, 2, 5, 4), 10, 8)
    assert roi == pytest.approx([0.2, 0.25, 0.5, 0.5])
    cropped = crop_workzone_frames([frame], "workzone", roi)[0]
    assert cropped.shape == (4, 5, 3)
    assert np.array_equal(cropped, frame[2:6, 2:7])
    with pytest.raises(ValueError):
        validate_workzone_roi([0.8, 0.0, 0.3, 1.0])
    with pytest.raises(ValueError, match="不能覆盖"):
        calibrate_workzone(ROOT / "configs" / "base.yaml", ROOT / "configs" / "base.yaml", video_path="unused.mp4")


class _FakeCapture:
    def __init__(self, fps: float = 10.0, frame_count: int = 100):
        self.fps = fps
        self.frame_count = frame_count
        self.set_calls = []

    def get(self, prop):
        return {
            _FakeCv2.CAP_PROP_FPS: self.fps,
            _FakeCv2.CAP_PROP_FRAME_COUNT: self.frame_count,
        }.get(prop, 0)

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def read(self):
        return True, np.zeros((80, 120, 3), dtype=np.uint8)


class _FakeCv2:
    CAP_PROP_FPS = 1
    CAP_PROP_FRAME_COUNT = 2
    CAP_PROP_POS_MSEC = 3
    CAP_PROP_POS_FRAMES = 4
    FONT_HERSHEY_SIMPLEX = 5
    LINE_AA = 6
    WINDOW_NORMAL = 7

    def __init__(self):
        self.trackbar_position = 0
        self.initial_trackbar_position = None

    def namedWindow(self, _name, _mode):
        return None

    def createTrackbar(self, _name, _window, value, _maximum, _callback):
        self.trackbar_position = value
        self.initial_trackbar_position = value

    def getTrackbarPos(self, _name, _window):
        return self.trackbar_position

    def setTrackbarPos(self, _name, _window, value):
        self.trackbar_position = value

    def putText(self, *_args, **_kwargs):
        return None

    def imshow(self, _window, _frame):
        return None

    def waitKeyEx(self, _delay):
        return 13

    def waitKey(self, _delay):
        return 13

    def destroyWindow(self, _name):
        return None


def test_requested_workzone_frame_time_seeks_video_and_checks_bounds():
    capture = _FakeCapture()
    frame, timestamp = _read_frame_at_time(capture, _FakeCv2(), 4.5)
    assert frame.shape == (80, 120, 3)
    assert timestamp == 4.5
    assert capture.set_calls == [(_FakeCv2.CAP_PROP_POS_MSEC, 4500.0)]
    with pytest.raises(ValueError, match="不能小于"):
        _read_frame_at_time(capture, _FakeCv2(), -0.1)
    with pytest.raises(ValueError, match="超出视频时长"):
        _read_frame_at_time(capture, _FakeCv2(), 10.0)


def test_interactive_workzone_selector_starts_at_video_midpoint():
    capture, fake_cv2 = _FakeCapture(), _FakeCv2()
    frame, timestamp = _select_video_frame(capture, fake_cv2)
    assert frame.shape == (80, 120, 3)
    assert fake_cv2.initial_trackbar_position == 49
    assert timestamp == pytest.approx(4.9)
    assert (_FakeCv2.CAP_PROP_POS_FRAMES, 49) in capture.set_calls


def test_camera_workzone_rejects_video_time_option(tmp_path: Path):
    with pytest.raises(ValueError, match="只适用于 --video"):
        calibrate_workzone(
            ROOT / "configs" / "base.yaml",
            tmp_path / "station.local.yaml",
            camera_index=0,
            frame_time_s=1.0,
        )


def test_checkpoint_rejects_old_labels_and_input_mismatch():
    labels = {"version": 3, "labels": [{"key": key} for key in ["background", *ACTIONS]]}
    config = {"input": {"crop_mode": "workzone", "workzone_roi": [0.1, 0.2, 0.8, 0.7]}}
    checkpoint = {
        "model_name": "mc3_18",
        "labels": {"version": 2, "labels": [{"key": "background"}]},
        "config": config,
    }
    with pytest.raises(ValueError, match="标签协议"):
        validate_checkpoint_compatibility(checkpoint, "mc3_18", labels, config)
    checkpoint["labels"] = labels
    with pytest.raises(ValueError, match="ROI"):
        validate_checkpoint_compatibility(
            checkpoint,
            "mc3_18",
            labels,
            {"input": {"crop_mode": "full", "workzone_roi": [0, 0, 1, 1]}},
        )
    checkpoint["config"] = {
        **config,
        "data": {"window_s": 2.0},
        "model": {"num_frames": 16, "image_size": 224},
    }
    with pytest.raises(ValueError, match="帧数"):
        validate_checkpoint_compatibility(
            checkpoint,
            "mc3_18",
            labels,
            {
                **config,
                "data": {"window_s": 2.0},
                "model": {"num_frames": 32, "image_size": 224},
            },
        )


def test_action_events_and_robot_simulator(tmp_path: Path):
    emitter = ActionEventEmitter("camera_0", "mc3_18", "abc")
    assert emitter.update(1.0, "align_and_join_part", 0.8) is None
    assert emitter.update(1.5, "align_and_join_part", 0.9) is None
    completed = emitter.update(2.0, "background", 0.7)
    assert completed and completed.action == "align_and_join_part"
    assert emitter.update(2.5, "unknown", 0.2) is None

    segments = [
        {"start_s": index, "end_s": index + 0.8, "label": action, "confidence": 0.9}
        for index, action in enumerate(ACTIONS)
    ]
    events = events_from_segments(segments, "demo", "mc3_18", "abc")
    events_path, output_path = tmp_path / "events.jsonl", tmp_path / "robot.jsonl"
    write_events(events_path, events)
    result = simulate_robot(events_path, ROOT / "configs" / "hrc_workflow.yaml", output_path)
    assert result["events_read"] == 5
    assert [item["task"] for item in result["items"] if "task" in item] == [
        "tighten_fasteners",
        "transfer_workpiece",
    ]
    with output_path.open(encoding="utf-8") as handle:
        assert len(list(csv.reader(handle))) == 2


def test_event_flush_and_acknowledgement_gated_workflow():
    emitter = ActionEventEmitter("camera_0", "mc3_18", "abc")
    assert emitter.update(1.0, "pick_part", 0.9) is None
    flushed = emitter.flush(2.0)
    assert flushed and flushed.action == "pick_part" and flushed.end_s == 2.0
    assert emitter.flush(3.0) is None

    workflow = load_yaml(ROOT / "configs" / "hrc_workflow.yaml")
    assert workflow["robot_requests_enabled"] is False
    disabled = HRCWorkflowCoordinator(workflow)
    assert disabled.consume_action(
        {
            "schema_version": 1,
            "event_id": "disabled_pick",
            "event_type": "action_completed",
            "action": "pick_part",
            "confidence": 0.9,
        }
    ) == []
    disabled_outputs = disabled.consume_action(
        {
            "schema_version": 1,
            "event_id": "disabled_join",
            "event_type": "action_completed",
            "action": "align_and_join_part",
            "confidence": 0.9,
        }
    )
    assert any(item.get("warning") == "robot_requests_disabled" for item in disabled_outputs)

    coordinator = HRCWorkflowCoordinator({**workflow, "robot_requests_enabled": True})

    def action(event_id: str, label: str, confidence: float = 0.9) -> dict:
        return {
            "schema_version": 1,
            "event_id": event_id,
            "event_type": "action_completed",
            "action": label,
            "confidence": confidence,
        }

    assert coordinator.consume_action(action("pick", "pick_part")) == []
    request = coordinator.consume_action(action("join", "align_and_join_part"))[0]
    assert request["event_type"] == "robot_task_requested"
    assert request["task"] == "tighten_fasteners"
    busy = coordinator.consume_action(action("route_busy", "route_flexible_part"))[0]
    assert busy["warning"] == "action_while_robot_busy"
    assert coordinator.consume_robot_status(
        {"event_type": "robot_task_completed", "task_id": request["task_id"]}
    ) == []
    assert coordinator.consume_action(action("route", "route_flexible_part")) == []
    assert coordinator.consume_action(action("place", "place_part")) == []
    transfer = coordinator.consume_action(action("confirm", "confirm_ready"))[0]
    assert transfer["task"] == "transfer_workpiece"
    assert coordinator.consume_robot_status(
        {"event_type": "robot_task_completed", "task_id": transfer["task_id"]}
    ) == []
    assert coordinator.cycle_index == 1
    assert coordinator.consume_action(action("confirm", "confirm_ready")) == []
