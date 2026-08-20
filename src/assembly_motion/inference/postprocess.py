from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowPrediction:
    timestamp_s: float
    label: str
    label_id: int | None
    confidence: float
    probabilities: list[float]
    latency_ms: float | None = None
    candidate_label: str | None = None
    candidate_label_id: int | None = None
    candidate_confidence: float | None = None
    stable_state: str | None = None
    available_at_s: float | None = None


class ProbabilityEMA:
    def __init__(self, alpha: float) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("EMA alpha 必须位于 (0, 1]")
        self.alpha = alpha
        self.value: np.ndarray | None = None

    def update(self, probabilities) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if self.value is None:
            self.value = probabilities.copy()
        else:
            self.value = self.alpha * probabilities + (1.0 - self.alpha) * self.value
        self.value /= self.value.sum()
        return self.value.copy()


class OnlineTemporalState:
    """Debounce action changes and bridge short background/unknown gaps."""

    def __init__(self, min_segment_s: float, merge_gap_s: float) -> None:
        self.min_segment_s = min_segment_s
        self.merge_gap_s = merge_gap_s
        self.active_label = "unknown"
        self.active_label_id: int | None = None
        self.candidate_label = "unknown"
        self.candidate_label_id: int | None = None
        self.candidate_since = 0.0
        self.last_confident_s = float("-inf")

    def update(
        self, timestamp_s: float, label: str, label_id: int | None
    ) -> tuple[str, int | None, str]:
        if label not in {"unknown", "background"}:
            self.last_confident_s = timestamp_s
        elif (
            self.active_label not in {"unknown", "background"}
            and timestamp_s - self.last_confident_s <= self.merge_gap_s
        ):
            return self.active_label, self.active_label_id, "bridging_short_gap"

        if label == self.active_label:
            self.candidate_label = label
            self.candidate_label_id = label_id
            self.candidate_since = timestamp_s
            return self.active_label, self.active_label_id, "stable"
        if label != self.candidate_label:
            self.candidate_label = label
            self.candidate_label_id = label_id
            self.candidate_since = timestamp_s
            return self.active_label, self.active_label_id, "candidate_transition"
        if timestamp_s - self.candidate_since + 1e-9 >= self.min_segment_s:
            self.active_label = self.candidate_label
            self.active_label_id = self.candidate_label_id
            return self.active_label, self.active_label_id, "stable"
        return self.active_label, self.active_label_id, "candidate_transition"


def classify_probabilities(probabilities, label_keys: list[str], threshold: float) -> tuple[str, int | None, float]:
    probabilities = np.asarray(probabilities)
    label_id = int(probabilities.argmax())
    confidence = float(probabilities[label_id])
    if confidence < threshold:
        return "unknown", None, confidence
    return label_keys[label_id], label_id, confidence


def confidence_for_output(probabilities, label_id: int | None, fallback: float) -> float:
    """Return confidence for the displayed stable label, not a pending raw class."""
    if label_id is None:
        return float(fallback)
    probabilities = np.asarray(probabilities)
    if not 0 <= label_id < len(probabilities):
        raise ValueError(f"输出标签ID越界：{label_id}")
    return float(probabilities[label_id])


def windows_to_segments(
    windows: list[WindowPrediction | dict],
    video_duration_s: float,
    stride_s: float,
    min_segment_s: float,
    merge_gap_s: float,
) -> list[dict]:
    if not windows:
        return []
    normalized = [window.__dict__ if isinstance(window, WindowPrediction) else window for window in windows]
    normalized.sort(key=lambda item: float(item["timestamp_s"]))
    raw_segments: list[dict] = []
    for index, window in enumerate(normalized):
        timestamp = float(window["timestamp_s"])
        previous_timestamp = float(normalized[index - 1]["timestamp_s"]) if index else None
        next_timestamp = (
            float(normalized[index + 1]["timestamp_s"]) if index + 1 < len(normalized) else None
        )
        start_s = 0.0 if previous_timestamp is None else (previous_timestamp + timestamp) / 2
        end_s = video_duration_s if next_timestamp is None else (timestamp + next_timestamp) / 2
        if raw_segments and raw_segments[-1]["label"] == window["label"]:
            segment = raw_segments[-1]
            segment["end_s"] = end_s
            segment["window_count"] += 1
            segment["confidence_sum"] += float(window["confidence"])
            segment["confidence"] = segment["confidence_sum"] / segment["window_count"]
        else:
            raw_segments.append(
                {
                    "start_s": start_s,
                    "end_s": end_s,
                    "label": window["label"],
                    "label_id": window.get("label_id"),
                    "confidence": float(window["confidence"]),
                    "confidence_sum": float(window["confidence"]),
                    "window_count": 1,
                }
            )

    merged: list[dict] = []
    index = 0
    while index < len(raw_segments):
        current = raw_segments[index].copy()
        lookahead = index + 1
        while lookahead + 1 < len(raw_segments):
            gap = raw_segments[lookahead]
            following = raw_segments[lookahead + 1]
            gap_duration = float(gap["end_s"]) - float(gap["start_s"])
            if (
                following["label"] == current["label"]
                and gap_duration <= merge_gap_s
                and gap["label"] in {"unknown", "background"}
            ):
                current["end_s"] = following["end_s"]
                current["confidence_sum"] += following["confidence_sum"]
                current["window_count"] += following["window_count"]
                current["confidence"] = current["confidence_sum"] / current["window_count"]
                lookahead += 2
            else:
                break
        merged.append(current)
        index = lookahead

    result = []
    for segment in merged:
        duration = float(segment["end_s"]) - float(segment["start_s"])
        if duration + 1e-9 < min_segment_s and segment["label"] not in {"background", "unknown"}:
            segment["label"] = "unknown"
            segment["label_id"] = None
        segment.pop("confidence_sum", None)
        result.append(segment)
    return result
