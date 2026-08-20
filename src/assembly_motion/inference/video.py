from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data.io import probe_video, sha256_file
from ..hrc import events_from_segments, write_events
from .postprocess import (
    OnlineTemporalState,
    ProbabilityEMA,
    WindowPrediction,
    classify_probabilities,
    confidence_for_output,
    windows_to_segments,
)
from .predictor import ActionPredictor


def _sample_buffer(buffer: deque, num_frames: int) -> list[np.ndarray]:
    frames = [item[1] for item in buffer]
    if not frames:
        raise ValueError("推理缓冲区为空")
    indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    return [frames[index] for index in indices]


def _render_annotated_video(
    input_path: Path,
    output_video: Path,
    info,
    segments: list[dict],
    predictions: list[WindowPrediction],
) -> None:
    import cv2

    capture = cv2.VideoCapture(str(input_path))
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        info.fps,
        (info.width, info.height),
    )
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError(f"无法创建标注视频：{output_video}")
    segment_index = 0
    prediction_index = 0
    frame_index = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            timestamp_s = frame_index / info.fps
            while (
                segment_index + 1 < len(segments)
                and timestamp_s >= float(segments[segment_index]["end_s"])
            ):
                segment_index += 1
            stable = segments[segment_index] if segments else None
            while (
                prediction_index + 1 < len(predictions)
                and float(predictions[prediction_index + 1].timestamp_s) <= timestamp_s
            ):
                prediction_index += 1
            candidate = (
                predictions[prediction_index]
                if predictions and timestamp_s >= float(predictions[0].timestamp_s)
                else None
            )
            candidate_label = (
                candidate.candidate_label if candidate and candidate.candidate_label else "warming_up"
            )
            candidate_confidence = (
                float(candidate.candidate_confidence or 0.0) if candidate else 0.0
            )
            stable_label = str(stable["label"]) if stable else "warming_up"
            stable_confidence = float(stable.get("confidence", 0.0)) if stable else 0.0
            color = (
                (0, 200, 0)
                if stable_label not in {"unknown", "warming_up"}
                else (0, 165, 255)
            )
            cv2.rectangle(frame_bgr, (12, 12), (980, 112), (0, 0, 0), -1)
            cv2.putText(
                frame_bgr,
                f"candidate(aligned): {candidate_label}  confidence: {candidate_confidence:.3f}",
                (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 210, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                f"stable: {stable_label}  confidence: {stable_confidence:.3f}",
                (25, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                color,
                2,
                cv2.LINE_AA,
            )
            writer.write(frame_bgr)
            frame_index += 1
    finally:
        capture.release()
        writer.release()


def infer_video(
    config: dict,
    labels_path: str | Path,
    checkpoint_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
    save_windows: bool = False,
    events_output: str | Path | None = None,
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
    next_inference_s = window_s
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
                raw_label, raw_label_id, raw_confidence = classify_probabilities(
                    smoothed, predictor.label_keys, predictor.threshold
                )
                center_timestamp = max(0.0, timestamp_s - window_s / 2)
                stable_label, stable_label_id, stable_state = temporal_state.update(
                    center_timestamp, raw_label, raw_label_id
                )
                stable_confidence = confidence_for_output(
                    smoothed, stable_label_id, raw_confidence
                )
                predictions.append(
                    WindowPrediction(
                        timestamp_s=center_timestamp,
                        label=stable_label,
                        label_id=stable_label_id,
                        confidence=stable_confidence,
                        probabilities=smoothed.tolist(),
                        latency_ms=latency_ms,
                        candidate_label=raw_label,
                        candidate_label_id=raw_label_id,
                        candidate_confidence=raw_confidence,
                        stable_state=stable_state,
                        available_at_s=timestamp_s,
                    )
                )
                next_inference_s += stride_s
            frame_index += 1
    finally:
        capture.release()

    segments = windows_to_segments(
        predictions,
        video_duration_s=info.duration_s,
        stride_s=stride_s,
        min_segment_s=float(inference["min_segment_s"]),
        merge_gap_s=float(inference["merge_gap_s"]),
    )
    _render_annotated_video(input_path, output_video, info, segments, predictions)
    segments_csv = output_dir / f"{input_path.stem}_segments.csv"
    with segments_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=["start_s", "end_s", "label", "label_id", "confidence", "window_count"],
        )
        writer_csv.writeheader()
        writer_csv.writerows(segments)
    event_path = Path(events_output) if events_output else output_dir / f"{input_path.stem}_events.jsonl"
    events = events_from_segments(
        segments,
        source_id=input_path.stem,
        model_name=predictor.bundle.name,
        checkpoint_sha256=sha256_file(checkpoint_path),
    )
    write_events(event_path, events)
    windows_csv = output_dir / f"{input_path.stem}_windows.csv"
    with windows_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = [
            "timestamp_s",
            "available_at_s",
            "candidate_label",
            "candidate_label_id",
            "candidate_confidence",
            "stable_label",
            "stable_label_id",
            "stable_confidence",
            "stable_state",
            "latency_ms",
        ]
        writer_csv = csv.DictWriter(handle, fieldnames=fieldnames)
        writer_csv.writeheader()
        for item in predictions:
            writer_csv.writerow(
                {
                    "timestamp_s": item.timestamp_s,
                    "available_at_s": item.available_at_s,
                    "candidate_label": item.candidate_label,
                    "candidate_label_id": item.candidate_label_id,
                    "candidate_confidence": item.candidate_confidence,
                    "stable_label": item.label,
                    "stable_label_id": item.label_id,
                    "stable_confidence": item.confidence,
                    "stable_state": item.stable_state,
                    "latency_ms": item.latency_ms,
                }
            )
    payload = {
        "input_video": str(input_path.resolve()),
        "output_video": str(output_video.resolve()),
        "duration_s": info.duration_s,
        "model": predictor.bundle.name,
        "threshold": predictor.threshold,
        "temperature": predictor.temperature,
        "calibration_source": predictor.calibration_source,
        "segments": segments,
        "window_predictions_csv": str(windows_csv.resolve()),
        "events": str(event_path.resolve()),
        "event_count": len(events),
    }
    if save_windows:
        payload["windows"] = [asdict(item) for item in predictions]
    timeline_json = output_dir / f"{input_path.stem}_timeline.json"
    timeline_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
