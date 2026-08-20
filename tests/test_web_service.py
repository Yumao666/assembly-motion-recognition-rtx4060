from __future__ import annotations

from pathlib import Path

import pytest

from assembly_motion.config import load_config
from assembly_motion.web import service


def test_safe_id_rejects_paths_and_accepts_project_ids():
    assert service.safe_id("phone_trial-01", "项目ID") == "phone_trial-01"
    with pytest.raises(ValueError):
        service.safe_id("../outside", "项目ID")


def test_model_profiles_cover_registry_models():
    assert set(service.MODEL_PROFILES) == {
        "pose_tcn", "mc3_18", "mvit_v2_s", "videomaev2_small"
    }
    assert service.MODEL_PROFILES["mc3_18"]["crop_mode"] == "full"
    assert service.MODEL_PROFILES["mvit_v2_s"]["crop_mode"] == "full"


def test_create_project_initializes_csv_files(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(service, "WEB_DATA", tmp_path / "web")
    result = service.create_project("trial")
    paths = service.project_paths("trial")
    assert result["project_id"] == "trial"
    assert paths["videos_csv"].read_text(encoding="utf-8-sig").startswith("video_id,path")
    assert paths["segments_csv"].read_text(encoding="utf-8-sig").startswith("video_id,start_s")
    assert paths["splits_csv"].read_text(encoding="utf-8-sig").startswith("subject_id,split")


def test_web_generated_config_keeps_background_candidates_inside_project(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(service, "WEB_DATA", tmp_path / "web")
    monkeypatch.setattr(service, "WEB_RUNS", tmp_path / "runs")
    service.create_project("trial")

    config_path = service.make_config("trial", "mc3_18", {}, "job01")
    config = load_config(config_path)
    paths = service.project_paths("trial")

    assert Path(config["data"]["background_candidates_csv"]) == paths[
        "background_candidates_csv"
    ].resolve()
    assert paths["root"].resolve() in Path(
        config["data"]["background_candidates_csv"]
    ).parents


def test_cli_and_web_training_entries_are_both_registered():
    from assembly_motion.cli import build_parser

    parser = build_parser()
    cli_args = parser.parse_args(
        ["train", "--config", "configs/mc3_18.yaml", "--run-name", "cli_trial"]
    )
    web_args = parser.parse_args(["web", "--port", "9000", "--no-browser"])
    assert cli_args.command == "train"
    assert cli_args.run_name == "cli_trial"
    assert web_args.command == "web"
    assert web_args.port == 9000

    collect_args = parser.parse_args(
        ["collect", "--subject-id", "S001", "--session-id", "S001_A"]
    )
    assert collect_args.fps is None
    assert collect_args.width is None
    assert collect_args.height is None


def test_web_training_pipeline_delegates_to_cli_train():
    source = (Path(service.__file__)).read_text(encoding="utf-8")
    assert '["train", "--config", str(config), "--run-name", job.id]' in source
