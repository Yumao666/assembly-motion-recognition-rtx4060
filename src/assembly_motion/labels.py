from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_yaml


@dataclass(frozen=True)
class ActionLabel:
    id: int
    key: str
    name_zh: str
    name_en: str
    start: str
    end: str
    confusions: tuple[str, ...]


class LabelMap:
    def __init__(
        self, labels: list[ActionLabel], version: int = 1, unknown_key: str = "unknown"
    ) -> None:
        ids = [label.id for label in labels]
        keys = [label.key for label in labels]
        if len(ids) != len(set(ids)) or len(keys) != len(set(keys)):
            raise ValueError("labels.yaml 中存在重复的 id 或 key")
        if sorted(ids) != list(range(len(ids))):
            raise ValueError("标签 id 必须从 0 开始连续编号")
        self.labels = sorted(labels, key=lambda item: item.id)
        self.by_key = {label.key: label for label in self.labels}
        self.by_id = {label.id: label for label in self.labels}
        self.version = int(version)
        self.unknown_key = str(unknown_key)

    @classmethod
    def from_file(cls, path: str | Path) -> LabelMap:
        raw = load_yaml(path)
        entries: list[dict[str, Any]] = raw.get("labels", [])
        if not entries:
            raise ValueError(f"标签文件为空：{path}")
        labels = [
            ActionLabel(
                id=int(item["id"]),
                key=str(item["key"]),
                name_zh=str(item.get("name_zh", item["key"])),
                name_en=str(item.get("name_en", item["key"])),
                start=str(item.get("start", "")),
                end=str(item.get("end", "")),
                confusions=tuple(item.get("confusions", [])),
            )
            for item in entries
        ]
        return cls(
            labels,
            version=int(raw.get("version", 1)),
            unknown_key=str(raw.get("unknown_key", "unknown")),
        )

    def __len__(self) -> int:
        return len(self.labels)

    def id_for(self, key: str) -> int:
        if key not in self.by_key:
            raise KeyError(f"未知动作标签：{key}")
        return self.by_key[key].id

    def key_for(self, label_id: int) -> str:
        return self.by_id[int(label_id)].key

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "unknown_key": self.unknown_key,
            "labels": [
                {
                    "id": label.id,
                    "key": label.key,
                    "name_zh": label.name_zh,
                    "name_en": label.name_en,
                    "start": label.start,
                    "end": label.end,
                    "confusions": list(label.confusions),
                }
                for label in self.labels
            ]
        }
