from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        truth, prediction = int(truth), int(prediction)
        if 0 <= truth < num_classes and 0 <= prediction < num_classes:
            matrix[truth, prediction] += 1
    return matrix


def classification_metrics(y_true, y_pred, num_classes: int, class_names: list[str] | None = None) -> dict:
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    per_class = []
    f1_values, recalls = [], []
    for class_id in range(num_classes):
        true_positive = int(matrix[class_id, class_id])
        false_positive = int(matrix[:, class_id].sum() - true_positive)
        false_negative = int(matrix[class_id, :].sum() - true_positive)
        support = int(matrix[class_id, :].sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        recalls.append(recall)
        per_class.append(
            {
                "id": class_id,
                "name": class_names[class_id] if class_names else str(class_id),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "samples": total,
    }


def segment_iou(first: dict, second: dict) -> float:
    intersection = max(0.0, min(float(first["end_s"]), float(second["end_s"])) - max(float(first["start_s"]), float(second["start_s"])))
    union = max(float(first["end_s"]), float(second["end_s"])) - min(float(first["start_s"]), float(second["start_s"]))
    return intersection / union if union > 0 else 0.0


def segment_metrics(
    ground_truth: list[dict],
    predictions: list[dict],
    iou_threshold: float = 0.5,
    duration_s: float | None = None,
) -> dict:
    matched_truth: set[int] = set()
    matches: list[tuple[int, int]] = []
    for prediction_index, prediction in sorted(
        enumerate(predictions), key=lambda item: float(item[1].get("confidence", 1.0)), reverse=True
    ):
        candidates = [
            (truth_index, segment_iou(truth, prediction))
            for truth_index, truth in enumerate(ground_truth)
            if truth_index not in matched_truth and truth["label"] == prediction["label"]
        ]
        if candidates:
            truth_index, best_iou = max(candidates, key=lambda item: item[1])
            if best_iou >= iou_threshold:
                matched_truth.add(truth_index)
                matches.append((truth_index, prediction_index))
    true_positive = len(matches)
    false_positive = len(predictions) - true_positive
    false_negative = len(ground_truth) - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    boundary_errors = []
    start_delays = []
    completion_delays = []
    for truth_index, prediction_index in matches:
        truth, prediction = ground_truth[truth_index], predictions[prediction_index]
        boundary_errors.extend(
            [
                abs(float(truth["start_s"]) - float(prediction["start_s"])),
                abs(float(truth["end_s"]) - float(prediction["end_s"])),
            ]
        )
        start_delays.append(float(prediction["start_s"]) - float(truth["start_s"]))
        completion_delays.append(float(prediction["end_s"]) - float(truth["end_s"]))
    false_triggers_per_hour = None
    if duration_s is not None and duration_s > 0:
        false_triggers_per_hour = false_positive / (duration_s / 3600.0)
    return {
        "segment_f1_iou_0.5": f1,
        "segment_precision": precision,
        "segment_recall": recall,
        "matched_segments": true_positive,
        "boundary_mae_s": float(np.mean(boundary_errors)) if boundary_errors else None,
        "start_detection_delay_mean_s": float(np.mean(start_delays)) if start_delays else None,
        "start_detection_delay_p50_s": float(np.percentile(start_delays, 50)) if start_delays else None,
        "start_detection_delay_p95_s": float(np.percentile(start_delays, 95)) if start_delays else None,
        "completion_delay_mean_s": (
            float(np.mean(completion_delays)) if completion_delays else None
        ),
        "completion_delay_p50_s": (
            float(np.percentile(completion_delays, 50)) if completion_delays else None
        ),
        "completion_delay_p95_s": (
            float(np.percentile(completion_delays, 95)) if completion_delays else None
        ),
        "false_triggers_per_hour": false_triggers_per_hour,
    }


def save_metrics(metrics: dict, output_dir: str | Path, prefix: str = "metrics") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{prefix}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    matrix = np.asarray(metrics.get("confusion_matrix", []))
    if matrix.size:
        np.savetxt(output_dir / f"{prefix}_confusion.csv", matrix, delimiter=",", fmt="%d")
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(8, 7))
            image = axis.imshow(matrix, cmap="Blues")
            figure.colorbar(image, ax=axis)
            axis.set_xlabel("Predicted")
            axis.set_ylabel("True")
            for row in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=7)
            figure.tight_layout()
            figure.savefig(output_dir / f"{prefix}_confusion.png", dpi=160)
            plt.close(figure)
        except Exception as exc:  # noqa: BLE001 - optional plot must never abort metrics
            (output_dir / f"{prefix}_confusion_plot_warning.txt").write_text(
                f"可选 PNG 混淆矩阵未生成：{exc}\nCSV 与 JSON 指标不受影响。\n",
                encoding="utf-8",
            )
