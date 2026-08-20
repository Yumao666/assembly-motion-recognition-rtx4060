from __future__ import annotations

from pathlib import Path

from ..config import dump_yaml
from .transforms import validate_workzone_roi

_VIDEO_WINDOW = "select representative frame"
_CAMERA_WINDOW = "capture representative frame"
_ROI_WINDOW = "draw workzone ROI - ENTER confirm / C cancel"


def normalized_roi_from_pixels(
    roi: tuple[int, int, int, int], frame_width: int, frame_height: int
) -> list[float]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("画面宽高必须大于0")
    x, y, width, height = roi
    normalized = [
        x / frame_width,
        y / frame_height,
        width / frame_width,
        height / frame_height,
    ]
    return list(validate_workzone_roi(normalized))


def _read_frame_at_time(capture, cv2, frame_time_s: float):
    if frame_time_s < 0:
        raise ValueError("--time 不能小于0秒")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps > 0 and frame_count > 0:
        duration_s = frame_count / fps
        if frame_time_s >= duration_s:
            raise ValueError(
                f"--time {frame_time_s:g}秒超出视频时长（约{duration_s:.3f}秒）"
            )
    capture.set(cv2.CAP_PROP_POS_MSEC, frame_time_s * 1000.0)
    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError(f"无法读取视频{frame_time_s:g}秒附近的画面")
    return frame, frame_time_s


def _put_selector_help(cv2, frame, line_one: str, line_two: str):
    preview = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for y, text in ((32, line_one), (66, line_two)):
        cv2.putText(preview, text, (18, y), font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, text, (18, y), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return preview


def _wait_key(cv2, delay_ms: int) -> int:
    wait = getattr(cv2, "waitKeyEx", cv2.waitKey)
    return int(wait(delay_ms))


def _select_video_frame(capture, cv2):
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError("无法读取视频帧率或总帧数；请使用 --time 指定代表帧")

    last_frame = max(0, frame_count - 1)
    slider_max = max(1, last_frame)
    selected_index = last_frame // 2
    displayed_index = -1
    selected_frame = None
    cv2.namedWindow(_VIDEO_WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("frame", _VIDEO_WINDOW, selected_index, slider_max, lambda _value: None)
    try:
        while True:
            selected_index = min(
                last_frame, int(cv2.getTrackbarPos("frame", _VIDEO_WINDOW))
            )
            if selected_index != displayed_index or selected_frame is None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, selected_index)
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError(f"无法读取视频第{selected_index}帧")
                selected_frame = frame
                displayed_index = selected_index
            selected_time_s = selected_index / fps
            preview = _put_selector_help(
                cv2,
                selected_frame,
                "Drag slider | J/L: 1 frame | A/D: 1 sec",
                f"frame {selected_index}/{last_frame}  time {selected_time_s:.3f}s  | ENTER/SPACE: use | ESC: cancel",
            )
            cv2.imshow(_VIDEO_WINDOW, preview)
            key = _wait_key(cv2, 30)
            if key in {13, 10, 32}:
                return selected_frame, selected_time_s
            if key == 27:
                raise ValueError("已取消工位ROI校准")
            step = 0
            if key in {ord("j"), ord("J")}:
                step = -1
            elif key in {ord("l"), ord("L")}:
                step = 1
            elif key in {ord("a"), ord("A")}:
                step = -max(1, round(fps))
            elif key in {ord("d"), ord("D")}:
                step = max(1, round(fps))
            if step:
                selected_index = min(last_frame, max(0, selected_index + step))
                cv2.setTrackbarPos("frame", _VIDEO_WINDOW, selected_index)
    finally:
        cv2.destroyWindow(_VIDEO_WINDOW)


def _capture_camera_frame(capture, cv2, pending_frame=None):
    cv2.namedWindow(_CAMERA_WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            if pending_frame is not None:
                frame, pending_frame = pending_frame, None
                ok = True
            else:
                ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("无法读取摄像头校准画面")
            preview = _put_selector_help(
                cv2,
                frame,
                "Arrange hands, parts and cable path inside the view",
                "ENTER/SPACE: capture representative frame | ESC: cancel",
            )
            cv2.imshow(_CAMERA_WINDOW, preview)
            key = _wait_key(cv2, 30)
            if key in {13, 10, 32}:
                return frame
            if key == 27:
                raise ValueError("已取消工位ROI校准")
    finally:
        cv2.destroyWindow(_CAMERA_WINDOW)


def calibrate_workzone(
    base_config: str | Path,
    output_config: str | Path,
    video_path: str | Path | None = None,
    camera_index: int | None = None,
    frame_time_s: float | None = None,
    camera_backend: str = "auto",
    camera_fourcc: str = "auto",
    camera_width: int = 1920,
    camera_height: int = 1080,
    camera_fps: float = 30.0,
) -> list[float]:
    if (video_path is None) == (camera_index is None):
        raise ValueError("必须且只能提供 video_path 或 camera_index")
    if Path(base_config).resolve() == Path(output_config).resolve():
        raise ValueError("ROI输出配置不能覆盖其基础配置；请使用 configs/*.local.yaml")
    if camera_index is not None and frame_time_s is not None:
        raise ValueError("--time 只适用于 --video，摄像头模式请在实时预览中截取代表帧")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("工位ROI校准需要 opencv-python") from exc

    pending_frame = None
    if video_path is not None:
        capture = cv2.VideoCapture(str(video_path), cv2.CAP_ANY)
        if not capture.isOpened():
            raise RuntimeError(f"无法打开ROI校准视频源：{video_path}")
    else:
        from .camera_device import open_camera

        capture, pending_frame, report = open_camera(
            int(camera_index),
            camera_width,
            camera_height,
            camera_fps,
            backend=camera_backend,
            fourcc=camera_fourcc,
            strict=False,
        )
        print(f"ROI校准摄像头设置：{report}")
    try:
        if video_path is not None:
            if frame_time_s is None:
                frame, selected_time_s = _select_video_frame(capture, cv2)
            else:
                frame, selected_time_s = _read_frame_at_time(capture, cv2, frame_time_s)
            print(f"已选择代表帧：{selected_time_s:.3f}秒")
        else:
            frame = _capture_camera_frame(capture, cv2, pending_frame=pending_frame)
    finally:
        capture.release()
    selection = cv2.selectROI(_ROI_WINDOW, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(_ROI_WINDOW)
    roi = tuple(int(value) for value in selection)
    if roi[2] <= 0 or roi[3] <= 0:
        raise ValueError("未选择有效的工位区域")
    normalized = normalized_roi_from_pixels(roi, frame.shape[1], frame.shape[0])
    dump_yaml(
        {
            "base": str(Path(base_config).resolve()),
            "input": {"crop_mode": "workzone", "workzone_roi": normalized},
        },
        output_config,
    )
    return normalized
