from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import load_yaml


@dataclass(frozen=True)
class ActionEvent:
    schema_version: int
    event_id: str
    event_type: str
    action: str
    start_s: float
    end_s: float
    confidence: float
    source_id: str
    model_name: str
    checkpoint_sha256: str


def _event(
    action: str,
    start_s: float,
    end_s: float,
    confidence: float,
    source_id: str,
    model_name: str,
    checkpoint_sha256: str,
) -> ActionEvent:
    return ActionEvent(
        schema_version=1,
        event_id=str(uuid.uuid4()),
        event_type="action_completed",
        action=action,
        start_s=float(start_s),
        end_s=float(end_s),
        confidence=float(confidence),
        source_id=source_id,
        model_name=model_name,
        checkpoint_sha256=checkpoint_sha256,
    )


def events_from_segments(
    segments: list[dict], source_id: str, model_name: str, checkpoint_sha256: str
) -> list[ActionEvent]:
    return [
        _event(
            str(segment["label"]),
            float(segment["start_s"]),
            float(segment["end_s"]),
            float(segment.get("confidence", 0.0)),
            source_id,
            model_name,
            checkpoint_sha256,
        )
        for segment in segments
        if segment.get("label") not in {"background", "unknown", "warming_up"}
    ]


def write_events(path: str | Path, events: list[ActionEvent | dict], append: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        for event in events:
            payload = asdict(event) if isinstance(event, ActionEvent) else event
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


class ActionEventEmitter:
    """Emit one completion event when a debounced action changes or ends."""

    def __init__(self, source_id: str, model_name: str, checkpoint_sha256: str) -> None:
        self.source_id = source_id
        self.model_name = model_name
        self.checkpoint_sha256 = checkpoint_sha256
        self.active_action: str | None = None
        self.start_s = 0.0
        self.confidences: list[float] = []

    def update(self, timestamp_s: float, action: str, confidence: float) -> ActionEvent | None:
        is_action = action not in {"background", "unknown", "warming_up"}
        if self.active_action is None:
            if is_action:
                self.active_action = action
                self.start_s = float(timestamp_s)
                self.confidences = [float(confidence)]
            return None
        if action == self.active_action:
            self.confidences.append(float(confidence))
            return None

        completed = _event(
            self.active_action,
            self.start_s,
            float(timestamp_s),
            sum(self.confidences) / max(1, len(self.confidences)),
            self.source_id,
            self.model_name,
            self.checkpoint_sha256,
        )
        self.active_action = action if is_action else None
        self.start_s = float(timestamp_s)
        self.confidences = [float(confidence)] if is_action else []
        return completed

    def flush(self, timestamp_s: float) -> ActionEvent | None:
        """Complete the active action when a stream ends, then reset the emitter."""
        if self.active_action is None:
            return None
        completed = _event(
            self.active_action,
            self.start_s,
            max(float(timestamp_s), self.start_s),
            sum(self.confidences) / max(1, len(self.confidences)),
            self.source_id,
            self.model_name,
            self.checkpoint_sha256,
        )
        self.active_action = None
        self.confidences = []
        return completed


def _read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class HRCWorkflowCoordinator:
    """Deterministic acknowledgement-gated workflow; it never controls a real robot."""

    def __init__(self, workflow: dict, state: dict | None = None) -> None:
        self.steps = list(workflow.get("steps", []))
        if not self.steps:
            raise ValueError("工作流缺少 steps")
        for step in self.steps:
            if step.get("type") not in {"human_action", "robot_task"}:
                raise ValueError(f"非法工作流步骤：{step}")
        state = state or {}
        self.step_index = int(state.get("step_index", 0)) % len(self.steps)
        self.cycle_index = int(state.get("cycle_index", 0))
        self.pending_task_id = state.get("pending_task_id")
        self.pending_task = state.get("pending_task")
        self.processed_event_ids = set(state.get("processed_event_ids", []))
        self.robot_requests_enabled = bool(workflow.get("robot_requests_enabled", True))

    @property
    def current_step(self) -> dict:
        return self.steps[self.step_index]

    def to_state(self) -> dict:
        return {
            "schema_version": 1,
            "step_index": self.step_index,
            "cycle_index": self.cycle_index,
            "pending_task_id": self.pending_task_id,
            "pending_task": self.pending_task,
            "processed_event_ids": sorted(self.processed_event_ids),
        }

    def _warning(self, warning: str, **values) -> dict:
        return {
            "schema_version": 1,
            "event_type": "workflow_warning",
            "warning": warning,
            "cycle_index": self.cycle_index,
            "status": "simulated",
            **values,
        }

    def consume_action(self, event: dict) -> list[dict]:
        if event.get("event_type") != "action_completed":
            return []
        event_id = str(event.get("event_id", ""))
        if not event_id:
            return [self._warning("missing_event_id")]
        if event_id in self.processed_event_ids:
            return []
        self.processed_event_ids.add(event_id)
        if self.pending_task_id:
            return [
                self._warning(
                    "action_while_robot_busy",
                    trigger_event_id=event_id,
                    observed_action=event.get("action"),
                    pending_task_id=self.pending_task_id,
                )
            ]
        step = self.current_step
        if step.get("type") != "human_action":
            return [
                self._warning(
                    "robot_ack_required",
                    trigger_event_id=event_id,
                    observed_action=event.get("action"),
                )
            ]
        action = str(event.get("action", ""))
        expected = str(step.get("action", ""))
        if action != expected:
            return [
                self._warning(
                    "unexpected_action",
                    trigger_event_id=event_id,
                    observed_action=action,
                    expected_action=expected,
                )
            ]
        next_index = (self.step_index + 1) % len(self.steps)
        next_step = self.steps[next_index]
        if next_step.get("type") == "robot_task":
            confidence = float(event.get("confidence", 0.0))
            minimum = float(next_step.get("minimum_trigger_confidence", 0.0))
            if confidence < minimum:
                return [
                    self._warning(
                        "low_confidence_for_robot",
                        trigger_event_id=event_id,
                        observed_action=action,
                        confidence=confidence,
                        minimum_confidence=minimum,
                    )
                ]
        self.step_index = next_index
        if next_step.get("type") != "robot_task":
            return []
        if not self.robot_requests_enabled:
            return [
                self._warning(
                    "robot_requests_disabled",
                    trigger_event_id=event_id,
                    task=next_step.get("task"),
                )
            ]
        task_id = str(uuid.uuid4())
        self.pending_task_id = task_id
        self.pending_task = str(next_step.get("task", ""))
        return [
            {
                "schema_version": 1,
                "event_id": str(uuid.uuid4()),
                "event_type": "robot_task_requested",
                "task_id": task_id,
                "trigger_event_id": event_id,
                "task": self.pending_task,
                "cycle_index": self.cycle_index,
                "status": "simulated",
            }
        ]

    def consume_robot_status(self, event: dict) -> list[dict]:
        event_type = str(event.get("event_type", ""))
        if event_type not in {"robot_task_completed", "robot_task_failed"}:
            return []
        task_id = str(event.get("task_id", ""))
        if not self.pending_task_id:
            return [self._warning("unexpected_robot_status", task_id=task_id)]
        if task_id != self.pending_task_id:
            return [
                self._warning(
                    "robot_task_id_mismatch",
                    task_id=task_id,
                    expected_task_id=self.pending_task_id,
                )
            ]
        if event_type == "robot_task_failed":
            return [
                self._warning(
                    "robot_task_failed",
                    task_id=task_id,
                    task=self.pending_task,
                )
            ]
        completed_step = self.current_step
        self.pending_task_id = None
        self.pending_task = None
        self.step_index = (self.step_index + 1) % len(self.steps)
        if bool(completed_step.get("cycle_end", False)):
            self.cycle_index += 1
        return []


def _load_state(path: str | Path | None) -> dict:
    if path and Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def _save_state(path: str | Path | None, coordinator: HRCWorkflowCoordinator) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(coordinator.to_state(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def coordinate_hrc(
    actions_path: str | Path,
    workflow_path: str | Path,
    output_path: str | Path,
    robot_status_path: str | Path | None = None,
    state_path: str | Path | None = None,
    follow: bool = False,
    poll_interval_s: float = 0.25,
) -> dict:
    workflow = load_yaml(workflow_path)
    saved = _load_state(state_path)
    coordinator = HRCWorkflowCoordinator(workflow, saved.get("workflow"))
    offsets = dict(saved.get("offsets", {"actions": 0, "robot_status": 0}))
    emitted = 0

    def new_rows(path: str | Path | None, key: str) -> list[dict]:
        if not path or not Path(path).exists():
            return []
        rows = _read_jsonl(path)
        start = min(int(offsets.get(key, 0)), len(rows))
        offsets[key] = len(rows)
        return rows[start:]

    if not Path(output_path).exists():
        write_events(output_path, [])
    while True:
        outputs: list[dict] = []
        for status in new_rows(robot_status_path, "robot_status"):
            outputs.extend(coordinator.consume_robot_status(status))
        for event in new_rows(actions_path, "actions"):
            outputs.extend(coordinator.consume_action(event))
        if outputs:
            write_events(output_path, outputs, append=True)
            emitted += len(outputs)
        if state_path:
            state = {"workflow": coordinator.to_state(), "offsets": offsets}
            target = Path(state_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        if not follow:
            break
        time.sleep(max(0.05, poll_interval_s))
    return {
        "outputs": emitted,
        "state": coordinator.to_state(),
        "output": str(Path(output_path).resolve()),
    }


def simulate_robot(
    events_path: str | Path, workflow_path: str | Path, output_path: str | Path | None = None
) -> dict:
    # The simulator may exercise task hand-offs even when the checked-in workflow keeps
    # real robot requests disabled. This override is process-local and is never persisted.
    workflow = {**load_yaml(workflow_path), "robot_requests_enabled": True}
    coordinator = HRCWorkflowCoordinator(workflow)
    outputs: list[dict] = []
    simulated_confirmations = 0
    events = _read_jsonl(events_path)
    for event in events:
        produced = coordinator.consume_action(event)
        outputs.extend(produced)
        for request in produced:
            if request.get("event_type") != "robot_task_requested":
                continue
            completed = {
                "schema_version": 1,
                "event_id": str(uuid.uuid4()),
                "event_type": "robot_task_completed",
                "task_id": request["task_id"],
                "task": request["task"],
                "status": "simulated",
            }
            outputs.extend(coordinator.consume_robot_status(completed))
            simulated_confirmations += 1
    if output_path:
        write_events(output_path, outputs)
    else:
        for payload in outputs:
            print(json.dumps(payload, ensure_ascii=False))
    return {
        "events_read": len(events),
        "outputs": len(outputs),
        "simulated_confirmations": simulated_confirmations,
        "items": outputs,
    }
