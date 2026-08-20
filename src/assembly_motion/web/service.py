from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from ..config import dump_yaml, load_config
from ..data.io import (
    SPLIT_FIELDS,
    VIDEO_FIELDS,
    append_csv,
    probe_video,
    read_csv,
    sha256_file,
    write_csv,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEB_DATA = PROJECT_ROOT / "data" / "web"
WEB_RUNS = PROJECT_ROOT / "runs" / "web"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

MODEL_PROFILES = {
    "mc3_18": {
        "title": "MC3-18（全画面基线）",
        "tier": "轻量/实验",
        "summary": "快速试验和ONNX部署；正式固定工位ROI训练请使用命令行校准配置",
        "frames": 16,
        "size": 112,
        "batch": 8,
        "crop_mode": "full",
        "config": "configs/mc3_18.yaml",
    },
    "mvit_v2_s": {
        "title": "MViT V2 Small（全画面基线）",
        "tier": "推荐/实验",
        "summary": "RTX 4060全画面实验；正式固定工位ROI训练请使用命令行校准配置",
        "frames": 16,
        "size": 224,
        "batch": 2,
        "crop_mode": "full",
        "config": "configs/mvit_v2_s.yaml",
    },
    "pose_tcn": {
        "title": "Pose-TCN",
        "tier": "CPU基线",
        "summary": "姿态消融与低算力基线，不适合精细手部动作主识别",
        "frames": 60,
        "size": 0,
        "batch": 16,
        "config": "configs/pose_tcn.yaml",
    },
    "videomaev2_small": {
        "title": "VideoMAE V2 Small",
        "tier": "研究",
        "summary": "高精度研究路线，需要官方源码与检查点",
        "frames": 32,
        "size": 224,
        "batch": 1,
        "config": "configs/videomaev2_small.yaml",
    },
}


def safe_id(value: str, name: str) -> str:
    value = value.strip()
    if not SAFE_ID.fullmatch(value):
        raise ValueError(f"{name}只能包含字母、数字、点、下划线和连字符，最长64字符")
    return value


def project_paths(project_id: str) -> dict[str, Path]:
    project_id = safe_id(project_id, "项目ID")
    root = WEB_DATA / project_id
    return {
        "root": root,
        "videos": root / "videos",
        "metadata": root / "metadata",
        "videos_csv": root / "metadata" / "videos.csv",
        "segments_csv": root / "metadata" / "segments.csv",
        "splits_csv": root / "metadata" / "splits.csv",
        "clips_csv": root / "processed" / "clips.csv",
        "background_candidates_csv": root / "processed" / "background_candidates.csv",
        "processed": root / "processed" / "videos",
        "configs": root / "configs",
    }


def create_project(project_id: str) -> dict:
    paths = project_paths(project_id)
    paths["videos"].mkdir(parents=True, exist_ok=True)
    paths["metadata"].mkdir(parents=True, exist_ok=True)
    paths["configs"].mkdir(parents=True, exist_ok=True)
    if not paths["videos_csv"].exists():
        write_csv(paths["videos_csv"], [], VIDEO_FIELDS)
    if not paths["segments_csv"].exists():
        from ..data.io import SEGMENT_FIELDS

        write_csv(paths["segments_csv"], [], SEGMENT_FIELDS)
    if not paths["splits_csv"].exists():
        write_csv(paths["splits_csv"], [], SPLIT_FIELDS)
    return {"project_id": project_id, "root": str(paths["root"])}


def list_projects() -> list[dict]:
    if not WEB_DATA.exists():
        return []
    result = []
    for directory in sorted(item for item in WEB_DATA.iterdir() if item.is_dir()):
        paths = project_paths(directory.name)
        videos = read_csv(paths["videos_csv"]) if paths["videos_csv"].exists() else []
        segments = read_csv(paths["segments_csv"]) if paths["segments_csv"].exists() else []
        result.append({"project_id": directory.name, "videos": len(videos), "segments": len(segments)})
    return result


def register_video(
    project_id: str,
    source_path: Path,
    original_name: str,
    video_id: str,
    subject_id: str,
    split: str,
    role: str,
) -> dict:
    paths = project_paths(project_id)
    create_project(project_id)
    video_id, subject_id = safe_id(video_id, "视频ID"), safe_id(subject_id, "主体ID")
    if split not in {"train", "val", "test"}:
        raise ValueError("split必须为train、val或test")
    existing = read_csv(paths["videos_csv"])
    if any(row["video_id"] == video_id for row in existing):
        raise ValueError(f"视频ID已存在：{video_id}")
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".avi"}:
        raise ValueError("仅支持MP4、MOV、M4V或AVI视频")
    destination = paths["videos"] / f"{video_id}{suffix}"
    source_path.replace(destination)
    try:
        info = probe_video(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    append_csv(
        paths["videos_csv"],
        {
            "video_id": video_id,
            "path": str(destination.resolve()),
            "subject_id": subject_id,
            "session_id": f"web_{subject_id}",
            "take_id": role,
            "camera_id": "uploaded",
            "view": "unspecified",
            "lighting": "unspecified",
            "occlusion": "unspecified",
            "fps": f"{info.fps:.6f}",
            "width": info.width,
            "height": info.height,
            "duration_s": f"{info.duration_s:.6f}",
            "sha256": sha256_file(destination),
        },
        VIDEO_FIELDS,
    )
    splits = read_csv(paths["splits_csv"])
    prior = next((row for row in splits if row["subject_id"] == subject_id), None)
    if prior and prior["split"] != split:
        destination.unlink(missing_ok=True)
        rows = [row for row in read_csv(paths["videos_csv"]) if row["video_id"] != video_id]
        write_csv(paths["videos_csv"], rows, VIDEO_FIELDS)
        raise ValueError(f"主体{subject_id}已经属于{prior['split']}，不能分配到{split}")
    if not prior:
        append_csv(paths["splits_csv"], {"subject_id": subject_id, "split": split}, SPLIT_FIELDS)
    return {**asdict(info), "video_id": video_id, "subject_id": subject_id, "split": split, "role": role}


def video_record(project_id: str, video_id: str) -> tuple[dict, Path]:
    paths = project_paths(project_id)
    row = next((item for item in read_csv(paths["videos_csv"]) if item["video_id"] == video_id), None)
    if not row:
        raise FileNotFoundError(video_id)
    return row, Path(row["path"]).resolve()


def make_config(project_id: str, model_name: str, options: dict, job_id: str) -> Path:
    if model_name not in MODEL_PROFILES:
        raise ValueError(f"未知模型：{model_name}")
    paths = project_paths(project_id)
    base = load_config(PROJECT_ROOT / MODEL_PROFILES[model_name]["config"])
    base.pop("_config_path", None)
    base["project"]["output_dir"] = str((WEB_RUNS / project_id).resolve())
    base["data"].update(
        {
            "root": str(paths["root"].resolve()),
            "videos_csv": str(paths["videos_csv"].resolve()),
            "segments_csv": str(paths["segments_csv"].resolve()),
            "splits_csv": str(paths["splits_csv"].resolve()),
            "clips_csv": str(paths["clips_csv"].resolve()),
            "background_candidates_csv": str(paths["background_candidates_csv"].resolve()),
            "pose_cache_dir": str((paths["root"] / "processed" / "poses").resolve()),
            "num_workers": int(options.get("num_workers", 0)),
        }
    )
    for key in ("epochs", "batch_size", "gradient_accumulation", "freeze_backbone_epochs"):
        if key in options:
            base["train"][key] = int(options[key])
    config_path = paths["configs"] / f"{job_id}.yaml"
    dump_yaml(base, config_path)
    return config_path


@dataclass
class Job:
    id: str
    kind: str
    project_id: str
    status: str = "queued"
    stage: str = "等待"
    progress: int = 0
    log_path: str = ""
    result: dict = field(default_factory=dict)
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def _new(self, kind: str, project_id: str) -> Job:
        job = Job(uuid.uuid4().hex[:12], kind, project_id)
        log_dir = WEB_RUNS / project_id / "jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job.log_path = str(log_dir / f"{job.id}.log")
        with self.lock:
            self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(job_id)
            payload = asdict(job)
        log = Path(job.log_path)
        payload["log"] = log.read_text(encoding="utf-8", errors="replace")[-20000:] if log.exists() else ""
        return payload

    def list(self) -> list[dict]:
        return [self.get(job.id) for job in reversed(list(self.jobs.values()))]

    def train(self, project_id: str, model_name: str, options: dict) -> Job:
        job = self._new("train", project_id)
        config = make_config(project_id, model_name, options, job.id)
        threading.Thread(
            target=self._run_train, args=(job, config, model_name), daemon=True
        ).start()
        return job

    def infer(self, project_id: str, model_name: str, checkpoint: str, video_id: str) -> Job:
        job = self._new("infer", project_id)
        config = make_config(project_id, model_name, {}, job.id)
        threading.Thread(
            target=self._run_infer,
            args=(job, config, Path(checkpoint), video_id),
            daemon=True,
        ).start()
        return job

    @staticmethod
    def _command(job: Job, arguments: list[str]) -> None:
        with Path(job.log_path).open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(arguments)}\n")
            log.flush()
            completed = subprocess.run(
                [sys.executable, "-m", "assembly_motion", *arguments],
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"},
                check=False,
            )
        if completed.returncode:
            raise RuntimeError(f"命令失败（退出码{completed.returncode}），请查看任务日志")

    def _run_train(self, job: Job, config: Path, model_name: str) -> None:
        try:
            job.status = "running"
            stages = [
                ("校验数据", 10, ["validate-data", "--config", str(config)]),
                ("视频预处理", 25, ["preprocess", "--config", str(config)]),
            ]
            if model_name == "pose_tcn":
                stages[1][2].append("--pose")
            for stage, progress, command in stages:
                job.stage, job.progress = stage, progress
                self._command(job, command)
            job.stage, job.progress = "训练模型", 45
            self._command(job, ["train", "--config", str(config), "--run-name", job.id])
            run_dir = WEB_RUNS / job.project_id / job.id
            job.result = {"run_dir": str(run_dir), "checkpoint": str(run_dir / "best.pt")}
            job.stage, job.progress, job.status = "完成", 100, "completed"
        except Exception as exc:  # noqa: BLE001
            job.status, job.stage, job.error = "failed", "失败", str(exc)

    def _run_infer(self, job: Job, config: Path, checkpoint: Path, video_id: str) -> None:
        try:
            job.status, job.stage, job.progress = "running", "视频识别", 20
            _, video_path = video_record(job.project_id, video_id)
            output = WEB_RUNS / job.project_id / "inference" / job.id
            self._command(
                job,
                [
                    "infer-video", "--config", str(config), "--checkpoint", str(checkpoint),
                    "--input", str(video_path), "--output", str(output), "--save-windows",
                ],
            )
            timeline = output / f"{video_path.stem}_timeline.json"
            result = {"output_dir": str(output), "timeline": str(timeline)}
            paths = project_paths(job.project_id)
            if any(row["video_id"] == video_id for row in read_csv(paths["segments_csv"])):
                job.stage, job.progress = "精度评估", 75
                evaluation = output / "evaluation"
                self._command(
                    job,
                    [
                        "evaluate", "--config", str(config), "--timeline-json", str(timeline),
                        "--video-id", video_id, "--output", str(evaluation),
                    ],
                )
                metrics = evaluation / "timeline_metrics.json"
                if metrics.exists():
                    result["metrics"] = json.loads(metrics.read_text(encoding="utf-8"))
            job.result = result
            job.stage, job.progress, job.status = "完成", 100, "completed"
        except Exception as exc:  # noqa: BLE001
            job.status, job.stage, job.error = "failed", "失败", str(exc)


JOBS = JobManager()


def checkpoints() -> list[dict]:
    result = []
    if not WEB_RUNS.exists():
        return result
    for path in WEB_RUNS.glob("*/*/best.pt"):
        config_path = path.parent / "config.yaml"
        model = "unknown"
        if config_path.exists():
            try:
                model = load_config(config_path)["model"]["name"]
            except Exception as exc:  # noqa: BLE001
                model = f"unreadable:{type(exc).__name__}"
        result.append(
            {
                "path": str(path.resolve()),
                "project_id": path.parents[1].name,
                "run_id": path.parent.name,
                "model": model,
                "modified": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(),
            }
        )
    return sorted(result, key=lambda item: item["modified"], reverse=True)


def recover_jobs() -> None:
    """Mark jobs interrupted by a server restart and expose their saved logs."""
    if not WEB_RUNS.exists():
        return
    for log_path in WEB_RUNS.glob("*/jobs/*.log"):
        job_id = log_path.stem
        if job_id in JOBS.jobs:
            continue
        job = Job(
            id=job_id,
            kind="unknown",
            project_id=log_path.parents[1].name,
            status="interrupted",
            stage="服务重启，任务已中断",
            log_path=str(log_path),
        )
        JOBS.jobs[job_id] = job
