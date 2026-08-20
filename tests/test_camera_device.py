from __future__ import annotations

import cv2
import numpy as np

from assembly_motion.data.camera_device import open_camera, printable_fourcc


class _FakeCapture:
    def __init__(self, _index: int, backend: int) -> None:
        self.backend = backend
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, _property: int, _value: float) -> bool:
        return True

    def read(self):
        height, width = (1080, 1920) if self.backend == cv2.CAP_MSMF else (720, 1280)
        return True, np.zeros((height, width, 3), dtype=np.uint8)

    def get(self, property_id: int) -> float:
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 1920 if self.backend == cv2.CAP_MSMF else 1280
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 1080 if self.backend == cv2.CAP_MSMF else 720
        if property_id == cv2.CAP_PROP_FPS:
            return 30.0
        if property_id == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*"MJPG"))
        return 0.0

    def getBackendName(self) -> str:
        return "MSMF" if self.backend == cv2.CAP_MSMF else "DSHOW"

    def release(self) -> None:
        self.released = True


def test_camera_open_reports_fallback_and_strict_retry(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
    capture, frame, report = open_camera(0, 1920, 1080, 30, strict=False)
    assert frame.shape[:2] == (720, 1280)
    assert report["status"] == "fallback"
    capture.release()

    capture, frame, report = open_camera(0, 1920, 1080, 30, strict=True)
    assert frame.shape[:2] == (1080, 1920)
    assert report["status"] == "accepted"
    assert report["backend"] == "MSMF"
    capture.release()


def test_unprintable_fourcc_is_reported_as_unknown():
    assert printable_fourcc(0xE436EB7D) == "unknown"
