from __future__ import annotations

from pathlib import Path

import pytest

from assembly_motion.annotation.storage import save_annotations, validate_annotation_payload
from assembly_motion.cli import build_parser
from assembly_motion.data.io import SEGMENT_FIELDS, read_csv, write_csv


def _payload():
    return [
        {
            "start_s": 1.0,
            "end_s": 2.5,
            "label": "pick_part",
            "hand": "right",
            "object": "part_a",
            "tool": "none",
            "quality": "ok",
        }
    ]


def test_annotation_command_is_registered():
    args = build_parser().parse_args(["annotate", "--video", "example.mp4"])
    assert args.command == "annotate"
    assert args.video_id is None
    assert not hasattr(args, "boxes_output")


def test_validate_annotation_payload_normalizes_rows():
    segments = _payload()
    clean_segments, clean_boxes = validate_annotation_payload(
        "v1", segments, [], {"background", "pick_part"}, 5.0
    )
    assert clean_segments[0]["video_id"] == "v1"
    assert clean_segments[0]["start_s"] == "1.000000"
    assert clean_boxes == []


@pytest.mark.parametrize(
    "segments,boxes",
    [
        (
            [
                {"start_s": 0, "end_s": 2, "label": "pick_part"},
                {"start_s": 1, "end_s": 3, "label": "background"},
            ],
            [],
        ),
        ([{"start_s": 0, "end_s": 6, "label": "pick_part"}], []),
        ([{"start_s": 0, "end_s": 1, "label": "invalid"}], []),
        ([{"start_s": 0, "end_s": 1, "label": "pick_part"}], [{"legacy": "box"}]),
    ],
)
def test_validate_annotation_payload_rejects_invalid_data(segments, boxes):
    with pytest.raises(ValueError):
        validate_annotation_payload("v1", segments, boxes, {"background", "pick_part"}, 5.0)


def test_validate_annotation_payload_rejects_non_finite_times():
    with pytest.raises(ValueError, match="越界"):
        validate_annotation_payload(
            "v1",
            [{"start_s": "nan", "end_s": 2.0, "label": "pick_part"}],
            [],
            {"pick_part"},
            5.0,
        )


def test_save_replaces_only_current_video_and_creates_backup(tmp_path: Path):
    segments_path, boxes_path = tmp_path / "segments.csv", tmp_path / "boxes.csv"
    write_csv(
        segments_path,
        [
            {"video_id": "v1", "start_s": 0, "end_s": 1, "label": "background"},
            {"video_id": "v2", "start_s": 0, "end_s": 1, "label": "background"},
        ],
        SEGMENT_FIELDS,
    )
    segments = _payload()
    clean_segments, clean_boxes = validate_annotation_payload(
        "v1", segments, [], {"pick_part"}, 5.0
    )
    result = save_annotations(segments_path, "v1", clean_segments)
    rows = read_csv(segments_path)
    assert [row["video_id"] for row in rows] == ["v2", "v1"]
    assert result["segments_backup"] and Path(result["segments_backup"]).exists()
    assert Path(result["segments_backup"]).parent.name == ".annotation_backups"
    assert result["dataset_video_count"] == 2
    assert result["dataset_segment_count"] == 2
    assert clean_boxes == []
    assert not boxes_path.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_annotation_frontend_has_no_box_tool():
    static = Path(__file__).parents[1] / "src" / "assembly_motion" / "annotation" / "static"
    source = (static / "app.js").read_text(encoding="utf-8")
    html = (static / "index.html").read_text(encoding="utf-8")
    assert "pendingBox" not in source
    assert "boxes.csv" not in html
    assert "汇总 CSV" in source
    assert "同一个汇总 segments.csv" in html
