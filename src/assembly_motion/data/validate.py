from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from ..labels import LabelMap
from .io import SEGMENT_FIELDS, SPLIT_FIELDS, VIDEO_FIELDS, probe_video, read_csv, sha256_file


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


def _missing_fields(rows: list[dict[str, str]], required: list[str], name: str, report: ValidationReport) -> None:
    if not rows:
        report.errors.append(f"{name} 没有数据行")
        return
    missing = [field for field in required if field not in rows[0]]
    if missing:
        report.errors.append(f"{name} 缺少字段：{', '.join(missing)}")


def validate_dataset(
    videos_csv: str | Path,
    segments_csv: str | Path,
    splits_csv: str | Path,
    labels_path: str | Path,
    data_root: str | Path | None = None,
    verify_hashes: bool = False,
    probe_videos: bool = True,
) -> ValidationReport:
    report = ValidationReport()
    videos_path = Path(videos_csv)
    videos = read_csv(videos_path)
    segments = read_csv(segments_csv)
    splits = read_csv(splits_csv)
    labels = LabelMap.from_file(labels_path)
    _missing_fields(videos, VIDEO_FIELDS, "videos.csv", report)
    _missing_fields(segments, SEGMENT_FIELDS, "segments.csv", report)
    _missing_fields(splits, SPLIT_FIELDS, "splits.csv", report)
    if report.errors:
        return report

    root = Path(data_root) if data_root else videos_path.parent.parent
    video_ids = [row["video_id"] for row in videos]
    duplicate_ids = [key for key, count in Counter(video_ids).items() if count > 1]
    if duplicate_ids:
        report.errors.append(f"重复 video_id：{duplicate_ids[:10]}")

    subjects = defaultdict(set)
    split_map: dict[str, str] = {}
    for row in splits:
        subject = row["subject_id"].strip()
        split = row["split"].strip().lower()
        if split not in {"train", "val", "test"}:
            report.errors.append(f"主体 {subject} 使用了非法 split：{split}")
        if subject in split_map and split_map[subject] != split:
            report.errors.append(f"主体泄漏：{subject} 同时属于 {split_map[subject]} 与 {split}")
        split_map[subject] = split

    info_by_id: dict[str, tuple[dict, float]] = {}
    hashes: dict[str, str] = {}
    for row in videos:
        video_id = row["video_id"]
        subject = row["subject_id"].strip()
        if subject not in split_map:
            report.errors.append(f"视频 {video_id} 的主体 {subject} 未出现在 splits.csv")
        else:
            subjects[split_map[subject]].add(subject)
        raw_path = Path(row["path"])
        video_path = raw_path if raw_path.is_absolute() else root / raw_path
        if not video_path.exists():
            report.errors.append(f"视频不存在：{video_path}")
            continue
        try:
            declared_duration = float(row["duration_s"])
            if probe_videos:
                info = probe_video(video_path)
                if info.duration_s <= 0 or info.width <= 0 or info.height <= 0:
                    report.errors.append(f"损坏或无法读取的视频：{video_path}")
                    continue
                if abs(info.duration_s - declared_duration) > max(0.25, 2 / max(info.fps, 1)):
                    report.warnings.append(
                        f"视频 {video_id} 声明时长 {declared_duration:.3f}s，实际 {info.duration_s:.3f}s"
                    )
                duration = info.duration_s
            else:
                duration = declared_duration
            info_by_id[video_id] = (row, duration)
        except (ValueError, OSError, RuntimeError) as exc:
            report.errors.append(f"探测视频失败 {video_path}：{exc}")
            continue
        declared_hash = row.get("sha256", "").strip().lower()
        if declared_hash:
            if declared_hash in hashes:
                report.errors.append(f"疑似重复视频：{video_id} 与 {hashes[declared_hash]} 的 SHA256 相同")
            hashes[declared_hash] = video_id
            if verify_hashes and sha256_file(video_path) != declared_hash:
                report.errors.append(f"SHA256 不一致：{video_id}")

    class_counts = Counter()
    intervals: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for row_index, row in enumerate(segments, start=2):
        video_id = row["video_id"]
        if video_id not in info_by_id:
            report.errors.append(f"segments.csv 第 {row_index} 行引用未知/不可读视频：{video_id}")
            continue
        label = row["label"].strip()
        if label not in labels.by_key:
            report.errors.append(f"segments.csv 第 {row_index} 行标签无效：{label}")
            continue
        try:
            start_s, end_s = float(row["start_s"]), float(row["end_s"])
        except ValueError:
            report.errors.append(f"segments.csv 第 {row_index} 行起止时间不是数字")
            continue
        duration = info_by_id[video_id][1]
        if start_s < 0 or end_s <= start_s or end_s > duration + 0.05:
            report.errors.append(
                f"segments.csv 第 {row_index} 行越界：[{start_s}, {end_s}] / {duration:.3f}s"
            )
            continue
        class_counts[label] += 1
        intervals[video_id].append((start_s, end_s, label))

    for video_id, items in intervals.items():
        items.sort()
        for previous, current in pairwise(items):
            if current[0] < previous[1] - 1e-6:
                report.errors.append(
                    f"视频 {video_id} 片段重叠：{previous[2]} [{previous[0]}, {previous[1]}] 与 "
                    f"{current[2]} [{current[0]}, {current[1]}]"
                )

    absent = [label.key for label in labels.labels if class_counts[label.key] == 0]
    if absent:
        report.warnings.append(f"无样本类别：{', '.join(absent)}")
    report.stats = {
        "videos": len(videos),
        "segments": len(segments),
        "class_counts": dict(class_counts),
        "subjects_by_split": {key: len(value) for key, value in subjects.items()},
    }
    return report


def save_validation_report(report: ValidationReport, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
