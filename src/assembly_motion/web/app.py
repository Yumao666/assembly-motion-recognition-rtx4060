from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..annotation.server import AnnotationApplication
from ..config import load_config
from .service import (
    JOBS,
    MODEL_PROFILES,
    PROJECT_ROOT,
    WEB_RUNS,
    checkpoints,
    create_project,
    list_projects,
    make_config,
    project_paths,
    recover_jobs,
    register_video,
    safe_id,
    video_record,
)

STATIC_DIR = Path(__file__).with_name("static")
ANNOTATION_STATIC = Path(__file__).parents[1] / "annotation" / "static"


class ProjectRequest(BaseModel):
    project_id: str


class TrainRequest(BaseModel):
    project_id: str
    model_name: str
    epochs: int = Field(3, ge=1, le=500)
    batch_size: int = Field(1, ge=1, le=128)
    gradient_accumulation: int = Field(2, ge=1, le=128)
    freeze_backbone_epochs: int = Field(1, ge=0, le=100)


class InferRequest(BaseModel):
    project_id: str
    model_name: str
    checkpoint: str
    video_id: str


class AnnotationPayload(BaseModel):
    segments: list[dict] = Field(default_factory=list)
    boxes: list[dict] = Field(default_factory=list)


def _annotation(project_id: str, video_id: str) -> AnnotationApplication:
    paths = project_paths(project_id)
    _, video = video_record(project_id, video_id)
    return AnnotationApplication(
        video, video_id, PROJECT_ROOT / "configs" / "labels.yaml",
        paths["segments_csv"],
    )


def _allowed_checkpoint(path: str, model_name: str) -> Path:
    requested = Path(path).resolve()
    root = WEB_RUNS.resolve()
    if root not in requested.parents or not requested.is_file() or requested.name != "best.pt":
        raise ValueError("只能使用工作台训练生成的best.pt检查点")
    known = next((item for item in checkpoints() if Path(item["path"]) == requested), None)
    if not known or known["model"] != model_name:
        raise ValueError("检查点与所选模型不匹配")
    return requested


def create_app() -> FastAPI:
    recover_jobs()
    app = FastAPI(title="Assembly Motion Studio", docs_url="/api/docs")
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")
    app.mount("/annotation-assets", StaticFiles(directory=ANNOTATION_STATIC), name="annotation-assets")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/system")
    def system():
        payload = {"python": True, "ffmpeg": bool(shutil.which("ffmpeg")), "cuda": False, "gpu": None}
        try:
            import torch

            payload["cuda"] = torch.cuda.is_available()
            payload["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except ImportError:
            pass
        return payload

    @app.get("/api/models")
    def models():
        return MODEL_PROFILES

    @app.get("/api/projects")
    def projects():
        return list_projects()

    @app.post("/api/projects")
    def new_project(payload: ProjectRequest):
        try:
            return create_project(payload.project_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/projects/{project_id}/videos")
    def videos(project_id: str):
        try:
            paths = project_paths(project_id)
            rows = read_rows(paths["videos_csv"])
            segment_rows = read_rows(paths["segments_csv"])
            split_map = {row["subject_id"]: row["split"] for row in read_rows(paths["splits_csv"])}
            counts: dict[str, int] = {}
            for row in segment_rows:
                counts[row["video_id"]] = counts.get(row["video_id"], 0) + 1
            return [
                {
                    **row,
                    "split": split_map.get(row["subject_id"], "unknown"),
                    "segment_count": counts.get(row["video_id"], 0),
                }
                for row in rows
            ]
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/projects/{project_id}/videos")
    async def upload_video(
        project_id: str,
        file: UploadFile = File(...),  # noqa: B008 - FastAPI dependency declaration
        video_id: str = Form(...),
        subject_id: str = Form(...),
        split: str = Form(...),
        role: str = Form("train"),
    ):
        suffix = Path(file.filename or "video.mp4").suffix
        temp_dir = project_paths(project_id)["root"] / "uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(suffix=suffix, dir=temp_dir)
        try:
            with open(handle, "wb", closefd=True) as output:  # noqa: ASYNC230
                while chunk := await file.read(1024 * 1024):
                    output.write(chunk)
            result = register_video(
                project_id, Path(temp_name), file.filename or "video.mp4",
                video_id, subject_id, split, role,
            )
            return result
        except (ValueError, RuntimeError, OSError) as exc:
            Path(temp_name).unlink(missing_ok=True)
            raise HTTPException(400, str(exc)) from exc
        finally:
            await file.close()

    @app.get("/api/projects/{project_id}/videos/{video_id}/file")
    def video_file(project_id: str, video_id: str):
        try:
            _, path = video_record(project_id, video_id)
            return FileResponse(path)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/projects/{project_id}/videos/{video_id}/annotation/state")
    def annotation_state(project_id: str, video_id: str):
        try:
            return _annotation(project_id, video_id).state()
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/projects/{project_id}/videos/{video_id}/annotation/save")
    def annotation_save(project_id: str, video_id: str, payload: AnnotationPayload):
        try:
            return {"ok": True, **_annotation(project_id, video_id).save(payload.model_dump())}
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/annotate/{project_id}/{video_id}", response_class=HTMLResponse)
    def annotation_page(project_id: str, video_id: str):
        safe_id(project_id, "项目ID")
        safe_id(video_id, "视频ID")
        html = (ANNOTATION_STATIC / "index.html").read_text(encoding="utf-8")
        html = html.replace('href="/style.css"', 'href="/annotation-assets/style.css"')
        html = html.replace('src="/app.js"', 'src="/annotation-assets/app.js"')
        api = quote(f"/api/projects/{project_id}/videos/{video_id}/annotation", safe="/")
        video = quote(f"/api/projects/{project_id}/videos/{video_id}/file", safe="/")
        html = html.replace("</head>", f'<script>history.replaceState(null,"",`?apiBase={api}&video={video}`)</script></head>')
        return html

    @app.post("/api/train")
    def train(payload: TrainRequest):
        try:
            job = JOBS.train(payload.project_id, payload.model_name, payload.model_dump())
            return {"job_id": job.id}
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/jobs")
    def jobs():
        return JOBS.list()

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        try:
            return JOBS.get(job_id)
        except KeyError as exc:
            raise HTTPException(404, "任务不存在") from exc

    @app.get("/api/checkpoints")
    def model_checkpoints():
        return checkpoints()

    @app.post("/api/infer")
    def infer(payload: InferRequest):
        try:
            checkpoint = _allowed_checkpoint(payload.checkpoint, payload.model_name)
            job = JOBS.infer(payload.project_id, payload.model_name, str(checkpoint), payload.video_id)
            return {"job_id": job.id}
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.websocket("/api/realtime")
    async def realtime(websocket: WebSocket):
        await websocket.accept()
        try:
            import numpy as np

            from ..inference.postprocess import ProbabilityEMA, classify_probabilities

            model_name = websocket.query_params.get("model", "")
            checkpoint = _allowed_checkpoint(websocket.query_params.get("checkpoint", ""), model_name)
            project_id = safe_id(websocket.query_params.get("project", ""), "项目ID")
            config_path = make_config(project_id, model_name, {}, f"realtime_{uuid_token()}")
            from ..inference.predictor import ActionPredictor

            predictor = await asyncio.to_thread(
                ActionPredictor, load_config(config_path), PROJECT_ROOT / "configs" / "labels.yaml", checkpoint
            )
            frames: deque = deque(maxlen=120)
            ema = ProbabilityEMA(0.6)
            started, last_prediction = None, 0.0
            await websocket.send_json({"status": "ready", "device": str(predictor.device)})
            while True:
                content = await websocket.receive_bytes()
                import cv2

                frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                now = time.monotonic()
                started = started or now
                frames.append((now, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                while frames and now - frames[0][0] > 2.2:
                    frames.popleft()
                if now - started < 2.0 or now - last_prediction < 0.5:
                    continue
                last_prediction = now
                indices = np.linspace(0, len(frames) - 1, predictor.bundle.num_frames).round().astype(int)
                sample = [frames[index][1] for index in indices]
                probabilities, latency = await asyncio.to_thread(predictor.predict, sample)
                smooth = ema.update(probabilities)
                label, label_id, confidence = classify_probabilities(
                    smooth, predictor.label_keys, predictor.threshold
                )
                await websocket.send_json(
                    {
                        "status": "prediction", "label": label, "label_id": label_id,
                        "confidence": confidence, "latency_ms": latency,
                        "device": str(predictor.device),
                    }
                )
        except WebSocketDisconnect:
            return
        except Exception as exc:  # noqa: BLE001
            await websocket.send_json({"status": "error", "error": str(exc)})
            await websocket.close()

    return app


def read_rows(path: Path) -> list[dict[str, str]]:
    from ..data.io import read_csv

    return read_csv(path) if path.exists() else []


def uuid_token() -> str:
    import uuid

    return uuid.uuid4().hex[:10]


def run_web(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("工作台包含真实视频和模型，只允许绑定本机地址")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(0.7, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")
