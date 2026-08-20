import numpy as np

from assembly_motion.fusion import fuse_probabilities, search_late_fusion_weight
from assembly_motion.inference.postprocess import (
    OnlineTemporalState,
    ProbabilityEMA,
    WindowPrediction,
    classify_probabilities,
    confidence_for_output,
    windows_to_segments,
)
from assembly_motion.metrics import classification_metrics, save_metrics, segment_metrics


def test_classification_metrics_macro_f1():
    result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], 2, ["a", "b"])
    assert result["accuracy"] == 0.75
    assert 0 < result["macro_f1"] < 1
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]


def test_confusion_plot_uses_headless_backend(tmp_path):
    metrics = classification_metrics([0, 1], [0, 1], 2, ["a", "b"])
    save_metrics(metrics, tmp_path, "headless")
    assert (tmp_path / "headless.json").is_file()
    assert (tmp_path / "headless_confusion.csv").is_file()
    assert (tmp_path / "headless_confusion.png").is_file()


def test_ema_and_unknown_are_distinct_from_background():
    ema = ProbabilityEMA(0.5)
    assert np.allclose(ema.update([1.0, 0.0]), [1.0, 0.0])
    smooth = ema.update([0.0, 1.0])
    assert np.allclose(smooth, [0.5, 0.5])
    label, label_id, confidence = classify_probabilities(smooth, ["background", "pick"], 0.6)
    assert (label, label_id, confidence) == ("unknown", None, 0.5)


def test_stable_output_confidence_matches_the_displayed_class():
    probabilities = np.array([0.1, 0.25, 0.65])
    assert confidence_for_output(probabilities, 1, 0.65) == 0.25
    assert confidence_for_output(probabilities, None, 0.65) == 0.65


def test_short_unknown_gap_merges_equal_actions_and_short_action_rejected():
    windows = [
        WindowPrediction(0.25, "pick_part", 1, 0.8, []),
        WindowPrediction(0.75, "unknown", None, 0.4, []),
        WindowPrediction(1.25, "pick_part", 1, 0.9, []),
    ]
    segments = windows_to_segments(windows, 1.5, 0.5, min_segment_s=0.75, merge_gap_s=0.5)
    assert len(segments) == 1
    assert segments[0]["label"] == "pick_part"
    assert segments[0]["end_s"] == 1.5


def test_segment_f1_and_boundary_error():
    truth = [{"start_s": 0.0, "end_s": 1.0, "label": "a"}]
    pred = [{"start_s": 0.1, "end_s": 1.1, "label": "a", "confidence": 0.9}]
    result = segment_metrics(truth, pred)
    assert result["segment_f1_iou_0.5"] == 1.0
    assert abs(result["boundary_mae_s"] - 0.1) < 1e-8


def test_online_temporal_state_requires_duration_and_bridges_short_gap():
    state = OnlineTemporalState(min_segment_s=0.75, merge_gap_s=0.5)
    assert state.update(0.0, "pick_part", 1)[0] == "unknown"
    assert state.update(0.5, "pick_part", 1)[0] == "unknown"
    assert state.update(1.0, "pick_part", 1)[0] == "pick_part"
    label, label_id, status = state.update(1.4, "unknown", None)
    assert (label, label_id, status) == ("pick_part", 1, "bridging_short_gap")


def test_calibrated_late_fusion_requires_explicit_calibration():
    rgb = np.array([[4.0, 0.0], [0.0, 4.0]])
    pose = np.array([[2.0, 0.0], [0.0, 2.0]])
    selection = search_late_fusion_weight(rgb, pose, [0, 1], 1.0, 1.0)
    calibration = {
        "rgb_temperature": 1.0,
        "pose_temperature": 1.0,
        "rgb_weight": selection["rgb_weight"],
        "pose_weight": selection["pose_weight"],
    }
    fused = fuse_probabilities(rgb, pose, calibration)
    assert fused.argmax(axis=1).tolist() == [0, 1]
