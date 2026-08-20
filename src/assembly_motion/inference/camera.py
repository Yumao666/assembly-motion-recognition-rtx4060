from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..data.io import sha256_file
from ..hrc import ActionEventEmitter, write_events
from .postprocess import (
    OnlineTemporalState,
    ProbabilityEMA,
    classify_probabilities,
    confidence_for_output,
)
from .predictor import ActionPredictor


def _put_latest(target_queue: queue.Queue, item) -> None:
    try:
        target_queue.put_nowait(item)
    except queue.Full:
        try:
            target_queue.get_nowait()
        except queue.Empty:
            pass
        target_queue.put_nowait(item)


def infer_camera(
    config: dict,
    labels_path: str | Path,
    checkpoint_path: str | Path,
    camera_index: int = 0,
    video_source: str | Path | None = None,
    headless: bool = False,
    max_seconds: float | None = None,
    events_output: str | Path | None = None,
    camera_backend: str = "auto",
    camera_fourcc: str = "auto",
    camera_width: int = 1920,
    camera_height: int = 1080,
    camera_fps: float = 30.0,
) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("实时推理需要 opencv-python") from exc

    predictor = ActionPredictor(config, labels_path, checkpoint_path)
    source = str(video_source) if video_source is not None else camera_index
    camera_report = None
    pending_frame = None
    if video_source is None:
        from ..data.camera_device import open_camera

        capture, pending_frame, camera_report = open_camera(
            camera_index,
            camera_width,
            camera_height,
            camera_fps,
            backend=camera_backend,
            fourcc=camera_fourcc,
            strict=False,
        )
    else:
        capture = cv2.VideoCapture(source, cv2.CAP_ANY)
        if not capture.isOpened():
            raise RuntimeError(f"无法打开视频源：{source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    inference_cfg = config["inference"]
    stride_s = float(config["data"]["inference_stride_s"])
    window_s = float(config["data"]["window_s"])
    queue_size = int(inference_cfg.get("queue_size", 2))
    inference_queue: queue.Queue = queue.Queue(maxsize=queue_size)
    display_queue: queue.Queue = queue.Queue(maxsize=1)
    result_queue: queue.Queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    capture_done = threading.Event()
    errors: list[Exception] = []
    stats = {"frames": 0}
    emitted_events = []
    event_path = Path(events_output) if events_output else None
    if event_path:
        write_events(event_path, [])
    event_emitter = ActionEventEmitter(
        source_id=Path(video_source).stem if video_source is not None else f"camera_{camera_index}",
        model_name=predictor.bundle.name,
        checkpoint_sha256=sha256_file(checkpoint_path),
    )
    started = time.perf_counter()

    def capture_worker() -> None:
        nonlocal pending_frame
        buffer: deque = deque(maxlen=max(2, round(window_s * fps)))
        next_inference_s = window_s
        frame_count = 0
        try:
            while not stop_event.is_set():
                if pending_frame is not None:
                    frame_bgr, pending_frame = pending_frame, None
                    ok = True
                else:
                    ok, frame_bgr = capture.read()
                if not ok:
                    break
                elapsed = time.perf_counter() - started
                stream_timestamp = frame_count / fps if video_source is not None else elapsed
                frame_count += 1
                stats["frames"] = frame_count
                _put_latest(display_queue, (stream_timestamp, frame_bgr))
                buffer.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                if stream_timestamp + 1e-9 >= next_inference_s:
                    frames = list(buffer)
                    indices = np.linspace(
                        0, len(frames) - 1, predictor.bundle.num_frames
                    ).round().astype(int)
                    _put_latest(
                        inference_queue,
                        (stream_timestamp, [frames[index] for index in indices]),
                    )
                    next_inference_s = stream_timestamp + stride_s
                if max_seconds is not None and stream_timestamp >= max_seconds:
                    break
        except Exception as exc:  # noqa: BLE001 - forward capture errors to display thread
            errors.append(exc)
            stop_event.set()
        finally:
            capture.release()
            capture_done.set()

    def inference_worker() -> None:
        ema = ProbabilityEMA(float(inference_cfg["ema_alpha"]))
        temporal_state = OnlineTemporalState(
            float(inference_cfg["min_segment_s"]), float(inference_cfg["merge_gap_s"])
        )
        try:
            while not stop_event.is_set() or not inference_queue.empty():
                try:
                    timestamp_s, sampled_frames = inference_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                probabilities, latency_ms = predictor.predict(sampled_frames)
                smoothed = ema.update(probabilities)
                raw_label, raw_label_id, raw_confidence = classify_probabilities(
                    smoothed, predictor.label_keys, predictor.threshold
                )
                center_timestamp = max(0.0, timestamp_s - window_s / 2)
                stable_label, stable_label_id, state = temporal_state.update(
                    center_timestamp, raw_label, raw_label_id
                )
                stable_confidence = confidence_for_output(
                    smoothed, stable_label_id, raw_confidence
                )
                event = event_emitter.update(
                    center_timestamp, stable_label, stable_confidence
                )
                if event:
                    emitted_events.append(event)
                    if event_path:
                        write_events(event_path, [event], append=True)
                _put_latest(
                    result_queue,
                    {
                        "candidate": {
                            "label": raw_label,
                            "label_id": raw_label_id,
                            "confidence": raw_confidence,
                        },
                        "stable": {
                            "label": stable_label,
                            "label_id": stable_label_id,
                            "confidence": stable_confidence,
                            "state": state,
                        },
                        "label": stable_label,
                        "label_id": stable_label_id,
                        "confidence": stable_confidence,
                        "latency_ms": latency_ms,
                        "timestamp_s": timestamp_s,
                        "state": state,
                    },
                )
        except Exception as exc:  # noqa: BLE001 - forward inference errors to display thread
            errors.append(exc)
            stop_event.set()

    result = {
        "candidate": {"label": "warming_up", "label_id": None, "confidence": 0.0},
        "stable": {
            "label": "warming_up",
            "label_id": None,
            "confidence": 0.0,
            "state": "warming_up",
        },
        "label": "warming_up",
        "label_id": None,
        "confidence": 0.0,
        "latency_ms": 0.0,
        "state": "warming_up",
    }
    capture_thread = threading.Thread(
        target=capture_worker, name="assembly-capture", daemon=True
    )
    inference_thread = threading.Thread(
        target=inference_worker, name="assembly-inference", daemon=True
    )
    capture_thread.start()
    inference_thread.start()

    last_stream_timestamp = 0.0
    try:
        while not capture_done.is_set() or not display_queue.empty():
            try:
                last_stream_timestamp, frame_bgr = display_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                while True:
                    result = result_queue.get_nowait()
            except queue.Empty:
                pass
            if headless:
                continue
            elapsed = time.perf_counter() - started
            display_fps = stats["frames"] / max(elapsed, 1e-6)
            cv2.rectangle(frame_bgr, (10, 10), (1080, 142), (0, 0, 0), -1)
            cv2.putText(
                frame_bgr,
                f"candidate: {result['candidate']['label']}  confidence: {result['candidate']['confidence']:.3f}",
                (24, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                f"stable: {result['stable']['label']}  confidence: {result['stable']['confidence']:.3f}  state: {result['stable']['state']}",
                (24, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                f"display FPS: {display_fps:.1f}  inference: {result['latency_ms']:.1f} ms  Q: quit",
                (24, 122),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("assembly-motion realtime", frame_bgr)
            if cv2.waitKey(1) & 0xFF in {ord("q"), ord("Q")}:
                stop_event.set()
                break
    finally:
        capture_done.wait(timeout=5.0)
        stop_event.set()
        capture_thread.join(timeout=5.0)
        inference_thread.join(timeout=5.0)
        try:
            while True:
                result = result_queue.get_nowait()
        except queue.Empty:
            pass
        if not headless:
            cv2.destroyAllWindows()
    final_event = event_emitter.flush(max(0.0, last_stream_timestamp - window_s / 2))
    if final_event:
        emitted_events.append(final_event)
        if event_path:
            write_events(event_path, [final_event], append=True)
    if errors:
        raise errors[0]
    return {
        **result,
        "frames": stats["frames"],
        "elapsed_s": time.perf_counter() - started,
        "stream_timestamp_s": last_stream_timestamp,
        "events_output": str(event_path.resolve()) if event_path else None,
        "event_count": len(emitted_events),
        "camera_settings": camera_report,
    }
