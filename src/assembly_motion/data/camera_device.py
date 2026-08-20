from __future__ import annotations

import json
import platform
from typing import Any


def _backend_options(cv2, backend: str) -> list[tuple[str, int]]:
    backend = backend.lower()
    mapping = {
        "dshow": ("DSHOW", cv2.CAP_DSHOW),
        "msmf": ("MSMF", cv2.CAP_MSMF),
        "any": ("ANY", cv2.CAP_ANY),
    }
    if backend == "auto":
        if platform.system() == "Windows":
            return [mapping["dshow"], mapping["msmf"], mapping["any"]]
        return [mapping["any"]]
    if backend not in mapping:
        raise ValueError("camera backend 必须为 auto、dshow、msmf 或 any")
    return [mapping[backend]]


def _fourcc_options(fourcc: str) -> list[str | None]:
    value = fourcc.strip().upper()
    if value == "AUTO":
        return ["MJPG", "YUY2", None]
    if value in {"DEFAULT", "NONE", ""}:
        return [None]
    if len(value) != 4:
        raise ValueError("FOURCC 必须是4个字符，或使用 auto/default")
    return [value]


def printable_fourcc(value: int) -> str:
    decoded = "".join(chr((value >> (8 * offset)) & 0xFF) for offset in range(4))
    return decoded if decoded and all(32 <= ord(char) <= 126 for char in decoded) else "unknown"


def open_camera(
    camera_index: int,
    width: int,
    height: int,
    fps: float,
    backend: str = "auto",
    fourcc: str = "auto",
    strict: bool = False,
) -> tuple[Any, Any, dict]:
    """Open one UVC camera with explicit fallbacks and return its verified settings."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("摄像头功能需要 opencv-python") from exc
    attempts: list[dict] = []
    previous_log_level = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") else None
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(2)
    try:
        for backend_name, backend_id in _backend_options(cv2, backend):
            for requested_fourcc in _fourcc_options(fourcc):
                capture = cv2.VideoCapture(camera_index, backend_id)
                attempt = {"backend": backend_name, "fourcc": requested_fourcc or "default"}
                if not capture.isOpened():
                    attempt["status"] = "open_failed"
                    attempts.append(attempt)
                    capture.release()
                    continue
                if requested_fourcc:
                    capture.set(
                        cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*requested_fourcc)
                    )
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_FPS, fps)
                ok, frame = capture.read()
                if not ok or frame is None:
                    attempt["status"] = "read_failed"
                    attempts.append(attempt)
                    capture.release()
                    continue
                actual_height, actual_width = frame.shape[:2]
                actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
                exact = (
                    actual_width == width
                    and actual_height == height
                    and (actual_fps <= 0 or abs(actual_fps - fps) <= 0.5)
                )
                report = {
                    "index": camera_index,
                    "status": "accepted" if exact else "fallback",
                    "backend": (
                        capture.getBackendName()
                        if hasattr(capture, "getBackendName")
                        else backend_name
                    ),
                    "requested_width": width,
                    "requested_height": height,
                    "requested_fps": fps,
                    "reported_width": actual_width,
                    "reported_height": actual_height,
                    "reported_fps": actual_fps,
                    "requested_fourcc": requested_fourcc or "default",
                    "reported_fourcc": printable_fourcc(
                        int(capture.get(cv2.CAP_PROP_FOURCC))
                    ),
                    "attempts": [*attempts, {**attempt, "status": "opened"}],
                }
                if strict and not exact:
                    attempts.append(
                        {
                            **attempt,
                            "status": "format_rejected",
                            "reported_width": actual_width,
                            "reported_height": actual_height,
                            "reported_fps": actual_fps,
                        }
                    )
                    capture.release()
                    continue
                return capture, frame, report
    finally:
        if previous_log_level is not None and hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(previous_log_level)
    raise RuntimeError(
        "无法打开满足要求的摄像头："
        + json.dumps(
            {
                "index": camera_index,
                "requested": [width, height, fps],
                "backend": backend,
                "fourcc": fourcc,
                "attempts": attempts,
            },
            ensure_ascii=False,
        )
    )
