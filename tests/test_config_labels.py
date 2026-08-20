from importlib.metadata import version
from pathlib import Path

import pytest

from assembly_motion.cli import build_parser
from assembly_motion.config import apply_overrides, deep_merge, load_config
from assembly_motion.labels import LabelMap

ROOT = Path(__file__).resolve().parents[1]


def test_cli_version_matches_installed_package_metadata(capsys):
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"assembly-motion {version('assembly-motion')}"


def test_label_map_is_contiguous_and_has_six_hrc_actions():
    labels = LabelMap.from_file(ROOT / "configs" / "labels.yaml")
    assert labels.version == 3
    assert len(labels) == 6
    assert labels.id_for("background") == 0
    assert labels.id_for("align_and_join_part") == 2
    assert labels.id_for("place_part") == 4
    assert labels.key_for(5) == "confirm_ready"


def test_deep_merge_and_override():
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}})
    assert merged == {"a": {"b": 9, "c": 2}}
    overridden = apply_overrides(merged, ["a.c=7", "new.enabled=true"])
    assert overridden["a"]["c"] == 7
    assert overridden["new"]["enabled"] is True


def test_child_config_inherits_base_and_resolves_paths():
    config = load_config(ROOT / "configs" / "mc3_18.yaml")
    assert config["model"]["name"] == "mc3_18"
    assert config["data"]["window_s"] == 2.0
    assert config["data"]["target_fps"] == 30
    assert Path(config["data"]["labels"]).is_absolute()


def test_workzone_config_keeps_model_and_changes_input_crop():
    config = load_config(ROOT / "configs" / "mvit_v2_s_workzone.yaml")
    assert config["model"]["name"] == "mvit_v2_s"
    assert config["input"]["crop_mode"] == "workzone"


def test_pose_baseline_does_not_freeze_a_random_backbone():
    config = load_config(ROOT / "configs" / "pose_tcn.yaml")
    assert config["model"]["pretrained"] is False
    assert config["train"]["freeze_backbone_epochs"] == 0


def test_config_base_cycle_is_rejected(tmp_path: Path):
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text("base: second.yaml\n", encoding="utf-8")
    second.write_text("base: first.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="循环引用"):
        load_config(first)


def test_workzone_cli_accepts_representative_frame_time():
    args = build_parser().parse_args(
        [
            "calibrate-workzone",
            "--config",
            "configs/phone_trial.local.yaml",
            "--video",
            "trial.mp4",
            "--time",
            "12.5",
            "--output",
            "configs/trial_calibrated.local.yaml",
        ]
    )
    assert args.time == 12.5
