from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from assembly_motion.data.camera_device import open_camera, printable_fourcc


def directshow_devices() -> list[str]:
    if platform.system() != "Windows":
        return []
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-PnpDevice -Class Camera -PresentOnly | Select-Object -ExpandProperty FriendlyName",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return []


def probe_index(
    index: int,
    requested_width: int,
    requested_height: int,
    requested_fps: int,
    seconds: float,
    backend: str = "auto",
    fourcc: str = "auto",
) -> dict:
    try:
        capture, first_frame, open_report = open_camera(
            index,
            requested_width,
            requested_height,
            requested_fps,
            backend=backend,
            fourcc=fourcc,
            strict=False,
        )
    except RuntimeError as exc:
        return {"index": index, "status": "not_found", "error": str(exc)}
    timestamps, frame_shapes = [time.perf_counter()], [first_frame.shape]
    started = time.perf_counter()
    try:
        while time.perf_counter() - started < seconds:
            before = time.perf_counter()
            ok, frame = capture.read()
            after = time.perf_counter()
            if not ok:
                break
            timestamps.append((before + after) / 2)
            frame_shapes.append(frame.shape)
        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        intervals = np.diff(timestamps)
        return {
            **open_report,
            "reported_width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "reported_height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "reported_fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "reported_fourcc": printable_fourcc(fourcc_value),
            "frames_read": len(timestamps),
            "actual_fps": float(1.0 / intervals.mean()) if len(intervals) else 0.0,
            "interval_std_ms": float(intervals.std() * 1000) if len(intervals) else None,
            "frame_shape": list(frame_shapes[-1]) if frame_shapes else None,
            "exposure_property": float(capture.get(cv2.CAP_PROP_EXPOSURE)),
            "auto_exposure_property": float(capture.get(cv2.CAP_PROP_AUTO_EXPOSURE)),
            "timestamp_note": "OpenCV host arrival time; hardware timestamp/synchronization requires vendor SDK",
            "manual_checks": [
                "从厂商型号页确认全局/滚动快门",
                "用厂商 SDK 确认 RGB/深度同步与硬件时间戳",
                "拍摄转盘或摆锤检查运动畸变",
                "用频闪/秒表检查掉帧与曝光时间",
            ],
        }
    finally:
        capture.release()


def probe_orbbec() -> dict:
    try:
        from pyorbbecsdk import Context
    except ImportError:
        return {"sdk_available": False, "devices": []}
    context = Context()
    devices = []
    device_list = context.query_devices()
    for index in range(device_list.get_count()):
        device = device_list.get_device_by_index(index)
        info = device.get_device_info()
        devices.append({"name": info.get_name(), "serial": "redacted", "index": index})
    return {"sdk_available": True, "devices": devices}


def main() -> int:
    parser = argparse.ArgumentParser(description="探测 USB/结构光相机的基础能力")
    parser.add_argument("--max-index", type=int, default=5)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    parser.add_argument("--fourcc", default="auto")
    parser.add_argument("--stop-after-misses", type=int, default=3)
    parser.add_argument("--output", default="runs/camera_probe.json")
    args = parser.parse_args()
    report = {
        "pnp_camera_names": directshow_devices(),
        "opencv_devices": [],
        "scan_results": [],
        "orbbec": probe_orbbec(),
    }
    misses = 0
    for index in range(args.max_index + 1):
        item = probe_index(
            index,
            args.width,
            args.height,
            args.fps,
            args.seconds,
            backend=args.backend,
            fourcc=args.fourcc,
        )
        report["scan_results"].append(item)
        if item["status"] != "not_found":
            report["opencv_devices"].append(item)
            misses = 0
        else:
            misses += 1
            if misses >= max(1, args.stop_after_misses):
                break
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["opencv_devices"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
