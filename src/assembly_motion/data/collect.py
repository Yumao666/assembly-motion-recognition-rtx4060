from __future__ import annotations

import time
import uuid
from pathlib import Path

from .camera_device import open_camera
from .io import VIDEO_FIELDS, append_csv, probe_video, sha256_file


def collect_camera(
    output_dir: str | Path,
    videos_csv: str | Path,
    camera_index: int,
    subject_id: str,
    session_id: str,
    take_id: str,
    camera_id: str,
    view: str,
    lighting: str,
    occlusion: str,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    backend: str = "auto",
    fourcc: str = "auto",
) -> list[Path]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("缺少 opencv-python") from exc
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    capture, first_frame, camera_report = open_camera(
        camera_index,
        width,
        height,
        fps,
        backend=backend,
        fourcc=fourcc,
        strict=True,
    )
    print(f"摄像头已通过正式采集格式检查：{camera_report}")
    writer = None
    current_path: Path | None = None
    started_at = 0.0
    recorded: list[Path] = []
    codec = cv2.VideoWriter_fourcc(*"avc1")
    print("按 R 开始/停止录制，按 Q 退出。原始视频不会被覆盖。")
    pending_frame = first_frame
    try:
        while True:
            if pending_frame is not None:
                frame, pending_frame = pending_frame, None
            else:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("摄像头取帧失败")
            if writer is not None:
                writer.write(frame)
                elapsed = time.perf_counter() - started_at
                cv2.putText(frame, f"REC {elapsed:6.1f}s", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(frame, "R: record/stop  Q: quit", (20, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.imshow("assembly-motion collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in {ord("r"), ord("R")}:
                if writer is None:
                    video_id = f"v_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                    current_path = output_dir / f"{video_id}.mp4"
                    writer = cv2.VideoWriter(str(current_path), codec, fps, (width, height))
                    if not writer.isOpened():
                        codec = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(current_path), codec, fps, (width, height))
                        if writer.isOpened():
                            print("警告：OpenCV没有可用H.264编码器，原始文件暂用MP4V；预处理会转为H.264。")
                    if not writer.isOpened():
                        raise RuntimeError("无法创建视频文件，请检查 OpenCV 编码器")
                    started_at = time.perf_counter()
                else:
                    writer.release()
                    writer = None
                    assert current_path is not None
                    info = probe_video(current_path)
                    append_csv(
                        videos_csv,
                        {
                            "video_id": current_path.stem,
                            "path": str(current_path.resolve()),
                            "subject_id": subject_id,
                            "session_id": session_id,
                            "take_id": take_id,
                            "camera_id": camera_id,
                            "view": view,
                            "lighting": lighting,
                            "occlusion": occlusion,
                            "fps": f"{info.fps:.6f}",
                            "width": info.width,
                            "height": info.height,
                            "duration_s": f"{info.duration_s:.6f}",
                            "sha256": sha256_file(current_path),
                        },
                        VIDEO_FIELDS,
                    )
                    recorded.append(current_path)
                    print(f"已保存：{current_path}")
                    current_path = None
            elif key in {ord("q"), ord("Q")}:
                break
    finally:
        if writer is not None:
            writer.release()
            print("退出时停止了当前录制；请检查文件后手动登记元数据。")
        capture.release()
        cv2.destroyAllWindows()
    return recorded
