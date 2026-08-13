from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data.io import probe_video
from .postprocess import (
    OnlineTemporalState,
    ProbabilityEMA,
    WindowPrediction,
    classify_probabilities,
    windows_to_segments,
)
from .predictor import ActionPredictor


def _sample_buffer(buffer: deque, num_frames: int) -> list[np.ndarray]:
    frames = [item[1] for item in buffer]
    if not frames:
        raise ValueError("推理缓冲区为空")
    indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    return [frames[index] for index in indices]


def infer_video(
    config: dict,
    labels_path: str | Path,
    checkpoint_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
    save_windows: bool = False,
) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("离线视频推理需要 opencv-python") from exc
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(input_path)
    predictor = ActionPredictor(config, labels_path, checkpoint_path)
    inference = config["inference"]
    window_s = float(config["data"]["window_s"])
    stride_s = float(config["data"]["inference_stride_s"])
    ema = ProbabilityEMA(float(inference["ema_alpha"]))
    temporal_state = OnlineTemporalState(
        float(inference["min_segment_s"]), float(inference["merge_gap_s"])
    )
    buffer: deque = deque(maxlen=max(2, round(window_s * info.fps)))
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{input_path}")
    output_video = output_dir / f"{input_path.stem}_annotated.mp4"
    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (info.width, info.height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"无法创建标注视频：{output_video}")
    next_inference_s = window_s
    current_label, current_confidence = "warming_up", 0.0
    predictions: list[WindowPrediction] = []
    frame_index = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            timestamp_s = frame_index / info.fps
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            buffer.append((timestamp_s, frame_rgb))
            if timestamp_s + 1e-9 >= next_inference_s:
                sampled = _sample_buffer(buffer, predictor.bundle.num_frames)
                probabilities, latency_ms = predictor.predict(sampled)
                smoothed = ema.update(probabilities)
                raw_label, raw_label_id, current_confidence = classify_probabilities(
                    smoothed, predictor.label_keys, predictor.threshold
                )
                center_timestamp = max(0.0, timestamp_s - window_s / 2)
                current_label, label_id, _state = temporal_state.update(
                    center_timestamp, raw_label, raw_label_id
                )
                predictions.append(
                    WindowPrediction(
                        timestamp_s=center_timestamp,
                        label=current_label,
                        label_id=label_id,
                        confidence=current_confidence,
                        probabilities=smoothed.tolist(),
                        latency_ms=latency_ms,
                    )
                )
                next_inference_s += stride_s
            color = (0, 200, 0) if current_label not in {"unknown", "warming_up"} else (0, 165, 255)
            cv2.rectangle(frame_bgr, (12, 12), (700, 78), (0, 0, 0), -1)
            cv2.putText(
                frame_bgr,
                f"action: {current_label}  confidence: {current_confidence:.3f}",
                (25, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
                cv2.LINE_AA,
            )
            writer.write(frame_bgr)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    segments = windows_to_segments(
        predictions,
        video_duration_s=info.duration_s,
        stride_s=stride_s,
        min_segment_s=float(inference["min_segment_s"]),
        merge_gap_s=float(inference["merge_gap_s"]),
    )
    segments_csv = output_dir / f"{input_path.stem}_segments.csv"
    with segments_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=["start_s", "end_s", "label", "label_id", "confidence", "window_count"],
        )
        writer_csv.writeheader()
        writer_csv.writerows(segments)
    payload = {
        "input_video": str(input_path.resolve()),
        "output_video": str(output_video.resolve()),
        "duration_s": info.duration_s,
        "model": predictor.bundle.name,
        "threshold": predictor.threshold,
        "temperature": predictor.temperature,
        "segments": segments,
    }
    if save_windows:
        payload["windows"] = [asdict(item) for item in predictions]
    timeline_json = output_dir / f"{input_path.stem}_timeline.json"
    timeline_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
