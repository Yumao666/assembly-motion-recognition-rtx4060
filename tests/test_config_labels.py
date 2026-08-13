from pathlib import Path

from assembly_motion.config import apply_overrides, deep_merge, load_config
from assembly_motion.labels import LabelMap

ROOT = Path(__file__).resolve().parents[1]


def test_label_map_is_contiguous_and_has_nine_actions():
    labels = LabelMap.from_file(ROOT / "configs" / "labels.yaml")
    assert len(labels) == 9
    assert labels.id_for("background") == 0
    assert labels.key_for(8) == "inspect_result"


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
    assert Path(config["data"]["labels"]).is_absolute()
