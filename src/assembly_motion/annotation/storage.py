from __future__ import annotations

import math
import os
import shutil
import threading
import uuid
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

from ..data.io import SEGMENT_FIELDS, read_csv, write_csv

_SAVE_LOCK = threading.Lock()


def rows_for_video(path: str | Path, video_id: str) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    return [row for row in read_csv(path) if row.get("video_id") == video_id]


def _backup(path: Path) -> Path | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = path.parent / ".annotation_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{path.stem}.{stamp}{path.suffix}.bak"
    shutil.copy2(path, backup)
    return backup


def _atomic_write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_csv(temporary, rows, fieldnames)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _replace_video_rows(
    path: Path, video_id: str, rows: list[dict], fieldnames: list[str]
) -> tuple[Path | None, list[dict]]:
    existing = read_csv(path) if path.exists() and path.stat().st_size else []
    retained = [row for row in existing if row.get("video_id") != video_id]
    backup = _backup(path)
    combined = [*retained, *rows]
    _atomic_write_csv(path, combined, fieldnames)
    return backup, combined


def validate_annotation_payload(
    video_id: str, segments: list[dict], boxes: list[dict], labels: set[str], duration_s: float
) -> tuple[list[dict], list[dict]]:
    if boxes:
        raise ValueError("当前动作分类项目已取消框标注；请仅保存动作起止时间和类别")
    clean_segments: list[dict] = []
    intervals: list[tuple[float, float]] = []
    for index, item in enumerate(segments, start=1):
        label = str(item.get("label", "")).strip()
        if label not in labels:
            raise ValueError(f"第 {index} 个片段的动作标签无效：{label}")
        start_s, end_s = float(item["start_s"]), float(item["end_s"])
        if (
            not math.isfinite(start_s)
            or not math.isfinite(end_s)
            or start_s < 0
            or end_s <= start_s
            or end_s > duration_s + 0.05
        ):
            raise ValueError(f"第 {index} 个片段时间越界：{start_s:.3f}-{end_s:.3f}s")
        intervals.append((start_s, end_s))
        clean_segments.append(
            {
                "video_id": video_id,
                "start_s": f"{start_s:.6f}",
                "end_s": f"{end_s:.6f}",
                "label": label,
                "hand": str(item.get("hand", "unspecified")),
                "object": str(item.get("object", "unspecified")),
                "tool": str(item.get("tool", "none")),
                "quality": str(item.get("quality", "ok")),
            }
        )
    ordered = sorted(intervals)
    if any(current[0] < previous[1] - 1e-6 for previous, current in pairwise(ordered)):
        raise ValueError("动作片段不能重叠；空白区间可留空或显式标为 background")

    return clean_segments, []


def save_annotations(
    segments_path: str | Path,
    video_id: str,
    segments: list[dict],
) -> dict[str, object]:
    segments_path = Path(segments_path).resolve()
    with _SAVE_LOCK:
        segment_backup, combined = _replace_video_rows(
            segments_path, video_id, segments, SEGMENT_FIELDS
        )
    video_ids = {row.get("video_id", "") for row in combined if row.get("video_id")}
    return {
        "segments": str(segments_path),
        "segments_backup": str(segment_backup) if segment_backup else None,
        "dataset_video_count": len(video_ids),
        "dataset_segment_count": len(combined),
    }
