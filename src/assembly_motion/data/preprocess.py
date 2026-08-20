from __future__ import annotations

import random
import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import median

from ..labels import LabelMap
from .io import CLIP_FIELDS, find_program, probe_video, read_csv, write_csv
from .sampling import background_gap_candidates

BACKGROUND_CANDIDATE_FIELDS = [
    "candidate_id",
    "split",
    "video_id",
    "gap_id",
    "gap_type",
    "start_s",
    "end_s",
    "sample_source",
    "selected",
    "reason",
]


def _stratified_background_sample(
    candidates: list[dict], target: int, rng: random.Random
) -> list[dict]:
    """Round-robin over videos and gaps, prioritising explicitly labelled background."""
    selected: list[dict] = []
    selected_ids: set[str] = set()
    for source in ("explicit_background", "auto_background"):
        grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for candidate in candidates:
            if candidate["sample_source"] == source:
                grouped[candidate["video_id"]][candidate["gap_id"]].append(candidate)
        video_queues: dict[str, deque] = {}
        for video_id in sorted(grouped):
            gap_queues: deque = deque()
            for gap_id in sorted(grouped[video_id]):
                values = grouped[video_id][gap_id]
                rng.shuffle(values)
                gap_queues.append(deque(values))
            video_queues[video_id] = gap_queues
        while any(video_queues.values()) and len(selected) < target:
            for video_id in sorted(video_queues):
                gaps = video_queues[video_id]
                if not gaps or len(selected) >= target:
                    continue
                values = gaps.popleft()
                candidate = values.popleft()
                selected.append(candidate)
                selected_ids.add(candidate["candidate_id"])
                if values:
                    gaps.append(values)
        if len(selected) >= target:
            break
    for candidate in candidates:
        candidate["selected"] = "true" if candidate["candidate_id"] in selected_ids else "false"
        candidate["reason"] = (
            "selected_stratified"
            if candidate["selected"] == "true"
            else "split_budget_exceeded"
        )
    return selected


def _matches_transcode_spec(info, fps: int, width: int, height: int) -> bool:
    return (
        abs(float(info.fps) - fps) <= 0.1
        and int(info.width) == width
        and int(info.height) == height
        and str(info.codec).lower() in {"h264", "avc1"}
    )


def transcode_cfr(
    source: str | Path,
    destination: str | Path,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> None:
    ffmpeg = find_program("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg。请先运行 scripts/setup_windows.ps1 -InstallFFmpeg")
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vf",
        scale,
        "-r",
        str(fps),
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(destination),
    ]
    subprocess.run(command, check=True)


def build_clip_index(
    videos_csv: str | Path,
    segments_csv: str | Path,
    splits_csv: str | Path,
    labels_path: str | Path,
    output_csv: str | Path,
    data_root: str | Path,
    background_candidates_csv: str | Path | None = None,
    processed_video_dir: str | Path | None = None,
    transcode: bool = True,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    window_s: float = 2.0,
    background_enabled: bool = True,
    background_guard_s: float = 0.25,
    background_stride_s: float = 1.0,
    background_target_per_class_ratio: float = 1.0,
    background_selection: str = "stratified",
    seed: int = 2026,
) -> list[dict]:
    if fps <= 0 or width <= 0 or height <= 0 or window_s <= 0:
        raise ValueError("目标帧率、宽度、高度和窗口时长必须大于0")
    if background_target_per_class_ratio < 0:
        raise ValueError("background_target_per_class_ratio 不能小于0")
    if background_selection != "stratified":
        raise ValueError("background_sampling.selection 当前仅支持 stratified")
    labels = LabelMap.from_file(labels_path)
    videos = read_csv(videos_csv)
    segments = read_csv(segments_csv)
    split_rows = read_csv(splits_csv)
    split_map = {row["subject_id"]: row["split"] for row in split_rows}
    root = Path(data_root)
    processed_dir = Path(processed_video_dir) if processed_video_dir else root / "processed" / "videos"
    by_id: dict[str, dict] = {}
    for video in videos:
        source = Path(video["path"])
        source = source if source.is_absolute() else root / source
        selected_path = source
        if transcode:
            selected_path = processed_dir / f"{video['video_id']}.mp4"
            reuse_existing = False
            if selected_path.exists():
                try:
                    reuse_existing = _matches_transcode_spec(
                        probe_video(selected_path), fps, width, height
                    )
                except Exception:  # noqa: BLE001 - a stale/corrupt derivative is replaceable
                    reuse_existing = False
            if not reuse_existing:
                transcode_cfr(source, selected_path, fps=fps, width=width, height=height)
            info = probe_video(selected_path)
            if not _matches_transcode_spec(info, fps, width, height):
                raise RuntimeError(
                    f"恒帧率转码校验失败：{selected_path} 实际为 "
                    f"{info.width}x{info.height}@{info.fps:.3f}fps/{info.codec}，目标为 "
                    f"{width}x{height}@{fps}fps/H.264"
                )
        info = probe_video(selected_path)
        by_id[video["video_id"]] = {
            **video,
            "selected_path": str(selected_path.resolve()),
            "selected_duration_s": info.duration_s,
            "split": split_map[video["subject_id"]],
        }

    rows: list[dict] = []
    clip_index = 0
    non_background_counts: dict[str, Counter] = defaultdict(Counter)
    action_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    explicit_background: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for segment in segments:
        video = by_id[segment["video_id"]]
        subject = video["subject_id"]
        split = video["split"]
        start_s, end_s = float(segment["start_s"]), float(segment["end_s"])
        if segment["label"] == "background":
            explicit_background[segment["video_id"]].append((start_s, end_s))
            continue
        action_intervals[segment["video_id"]].append((start_s, end_s))
        non_background_counts[split][segment["label"]] += 1
        rows.append(
            {
                "clip_id": f"{segment['video_id']}_{clip_index:06d}",
                "video_id": segment["video_id"],
                "path": video["selected_path"],
                "subject_id": subject,
                "split": split,
                "start_s": f"{start_s:.6f}",
                "end_s": f"{end_s:.6f}",
                "label": segment["label"],
                "label_id": labels.id_for(segment["label"]),
                "sample_source": "annotated_action",
            }
        )
        clip_index += 1

    if background_enabled:
        candidates_by_split: dict[str, list[dict]] = defaultdict(list)
        candidate_index = 0
        for video_id, video in by_id.items():
            candidates, _gaps = background_gap_candidates(
                float(video["selected_duration_s"]),
                action_intervals.get(video_id, []),
                window_s=window_s,
                guard_s=background_guard_s,
                stride_s=background_stride_s,
            )
            for item in candidates:
                start_s, end_s = float(item["start_s"]), float(item["end_s"])
                source = "auto_background"
                if any(
                    start_s >= explicit_start - 1e-9 and end_s <= explicit_end + 1e-9
                    for explicit_start, explicit_end in explicit_background.get(video_id, [])
                ):
                    source = "explicit_background"
                candidates_by_split[video["split"]].append(
                    {
                        "candidate_id": f"bg_{candidate_index:07d}",
                        "video_id": video_id,
                        "path": video["selected_path"],
                        "subject_id": video["subject_id"],
                        "split": video["split"],
                        "start_s": start_s,
                        "end_s": end_s,
                        "gap_id": item["gap_id"],
                        "gap_type": item["gap_type"],
                        "sample_source": source,
                        "selected": "false",
                        "reason": "split_budget_exceeded",
                    }
                )
                candidate_index += 1

        split_order = {"train": 0, "val": 1, "test": 2}
        for split, candidates in candidates_by_split.items():
            counts = list(non_background_counts.get(split, {}).values())
            target = round(median(counts) * background_target_per_class_ratio) if counts else 0
            rng = random.Random(seed + split_order.get(split, 99))
            selected = _stratified_background_sample(
                candidates, min(target, len(candidates)), rng
            )
            selected.sort(key=lambda item: (item["video_id"], item["start_s"]))
            for candidate in selected:
                rows.append(
                    {
                        "clip_id": f"{candidate['video_id']}_{clip_index:06d}",
                        "video_id": candidate["video_id"],
                        "path": candidate["path"],
                        "subject_id": candidate["subject_id"],
                        "split": candidate["split"],
                        "start_s": f"{candidate['start_s']:.6f}",
                        "end_s": f"{candidate['end_s']:.6f}",
                        "label": "background",
                        "label_id": labels.id_for("background"),
                        "sample_source": candidate["sample_source"],
                    }
                )
                clip_index += 1
        inventory = []
        for split in sorted(candidates_by_split):
            for candidate in sorted(
                candidates_by_split[split],
                key=lambda item: (item["video_id"], item["gap_id"], item["start_s"]),
            ):
                inventory.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "split": candidate["split"],
                        "video_id": candidate["video_id"],
                        "gap_id": candidate["gap_id"],
                        "gap_type": candidate["gap_type"],
                        "start_s": f"{candidate['start_s']:.6f}",
                        "end_s": f"{candidate['end_s']:.6f}",
                        "sample_source": candidate["sample_source"],
                        "selected": candidate["selected"],
                        "reason": candidate["reason"],
                    }
                )
        if background_candidates_csv:
            write_csv(background_candidates_csv, inventory, BACKGROUND_CANDIDATE_FIELDS)
    write_csv(output_csv, rows, CLIP_FIELDS)
    return rows
