from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ..data.io import probe_video
from ..labels import LabelMap
from .storage import rows_for_video, save_annotations, validate_annotation_payload

STATIC_DIR = Path(__file__).with_name("static")


class AnnotationApplication:
    def __init__(self, video_path, video_id, labels_path, segments_path, boxes_path=None) -> None:
        self.video_path = Path(video_path).resolve()
        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)
        self.video_id = video_id
        self.labels = LabelMap.from_file(labels_path)
        self.segments_path = Path(segments_path).resolve()
        self.info = probe_video(self.video_path)

    def state(self) -> dict:
        return {
            "video_id": self.video_id,
            "video_name": self.video_path.name,
            "duration_s": self.info.duration_s,
            "fps": self.info.fps,
            "width": self.info.width,
            "height": self.info.height,
            "segments_path": str(self.segments_path),
            "labels": [
                {"key": item.key, "name_zh": item.name_zh, "name_en": item.name_en}
                for item in self.labels.labels
            ],
            "segments": rows_for_video(self.segments_path, self.video_id),
        }

    def save(self, payload: dict) -> dict:
        segments, _boxes = validate_annotation_payload(
            self.video_id,
            payload.get("segments", []),
            payload.get("boxes", []),
            set(self.labels.by_key),
            self.info.duration_s,
        )
        result = save_annotations(self.segments_path, self.video_id, segments)
        return {**result, "segment_count": len(segments)}


def _handler(application: AnnotationApplication):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/state":
                self._json(application.state())
                return
            if path == "/video":
                self._send_video()
                return
            asset = "index.html" if path == "/" else path.removeprefix("/")
            candidate = (STATIC_DIR / asset).resolve()
            if STATIC_DIR.resolve() not in candidate.parents or not candidate.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_video(self):
            size = application.video_path.stat().st_size
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                bounds = range_header[6:].split("-", 1)
                start = int(bounds[0]) if bounds[0] else 0
                end = int(bounds[1]) if bounds[1] else end
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
            else:
                status = HTTPStatus.OK
            if start < 0 or start > end or start >= size:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            length = end - start + 1
            self.send_response(status)
            content_type = mimetypes.guess_type(application.video_path.name)[0] or "video/mp4"
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with application.video_path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                self._json({"ok": True, **application.save(payload)})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self._json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return Handler


def run_annotation_server(
    video_path,
    video_id,
    labels_path,
    segments_path,
    host="127.0.0.1",
    port=8765,
    open_browser=True,
) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("标注服务仅允许绑定本机 127.0.0.1/localhost")
    application = AnnotationApplication(video_path, video_id, labels_path, segments_path)
    server = ThreadingHTTPServer((host, port), _handler(application))
    url = f"http://{host}:{server.server_port}"
    print(f"标注工具已启动：{url}")
    print(f"汇总标注CSV：{application.segments_path}")
    print("按 Ctrl+C 关闭；不同video_id会合并到汇总CSV，旧快照保存在.annotation_backups。")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
