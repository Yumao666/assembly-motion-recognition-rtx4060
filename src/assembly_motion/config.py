from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def _require_yaml():
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError("缺少 PyYAML，请先执行 pip install -e .") from exc
    return yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    yaml = _require_yaml()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data or {}


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml = _require_yaml()
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    result = copy.deepcopy(config)
    yaml = _require_yaml()
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"配置覆盖项必须为 key=value：{item}")
        dotted_key, raw_value = item.split("=", 1)
        value = yaml.safe_load(raw_value)
        cursor = result
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise TypeError(f"无法覆盖非字典配置项：{dotted_key}")
        cursor[parts[-1]] = value
    return result


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    _seen: frozenset[Path] | None = None,
) -> dict[str, Any]:
    path = Path(path).resolve()
    seen = _seen or frozenset()
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ValueError(f"配置base存在循环引用：{chain}")
    seen = seen | {path}
    config = load_yaml(path)
    base_name = config.pop("base", None)
    if base_name:
        base_path = Path(base_name)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        base_config = load_config(base_path, _seen=seen)
        base_config.pop("_config_path", None)
        config = deep_merge(base_config, config)
    config["_config_path"] = str(path)
    config = apply_overrides(config, overrides)
    return resolve_project_paths(config)


def resolve_path(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    config_path = Path(config.get("_config_path", Path.cwd()))
    return (config_path.parent / path).resolve()


def resolve_project_paths(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    project_keys = ("output_dir",)
    data_keys = (
        "root",
        "videos_csv",
        "segments_csv",
        "splits_csv",
        "clips_csv",
        "background_candidates_csv",
        "labels",
        "pose_cache_dir",
    )
    model_keys = ("videomaev2_repo", "videomaev2_checkpoint")
    for section, keys in (("project", project_keys), ("data", data_keys), ("model", model_keys)):
        for key in keys:
            value = result.get(section, {}).get(key)
            if value:
                result[section][key] = str(resolve_path(value, result))
    resume = result.get("train", {}).get("resume")
    if resume:
        result["train"]["resume"] = str(resolve_path(resume, result))
    return result
