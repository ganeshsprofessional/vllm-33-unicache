"""Loads v0-format session traces (doc 03 §4.2)."""

import json
from dataclasses import dataclass
from pathlib import Path

from v1sim.config import TaskSpec, resolve_data_path


@dataclass(frozen=True)
class Turn:
    input_ids: list[int]
    response_ids: list[int]


@dataclass(frozen=True)
class Session:
    id: str
    task: str
    turns: list[Turn]


def parse_session(key: str, value: dict, task: str) -> Session:
    """Builds a `Session` from one JSONL entry `{key: value}`.

    Text fields are dropped. Turn *k*'s `input_ids` already contain the whole
    conversation so far (UniCache/vllm/simulator/data_parser.py:88-97).

    Raises:
        ValueError: If the entry is inconsistent.

    """
    if value.get("id", key) != key:
        raise ValueError(f"session {key!r} has id {value.get('id')!r}")
    num_turns = value["num_turns"]
    turns = []
    for k in range(1, num_turns + 1):
        raw = value.get(f"turn_{k}")
        if raw is None:
            raise ValueError(f"session {key!r}: missing turn_{k}")
        turn = Turn(list(raw["input_ids"]), list(raw["response_ids"]))
        if not turn.input_ids or not turn.response_ids:
            raise ValueError(f"session {key!r} turn {k}: empty input or response")
        turns.append(turn)
    extra = [k for k in value if k.startswith("turn_")][num_turns:]
    if extra:
        raise ValueError(f"session {key!r}: num_turns={num_turns} but has {extra}")
    return Session(id=key, task=task, turns=turns)


def load_sessions(task: TaskSpec, config_dir: Path | None = None) -> dict[str, Session]:
    """Reads at most `task.max_record` lines, in file order.

    Mirrors `read_simulator_data` (UniCache/vllm/simulator/data_parser.py:
    132-149), except that a duplicate session id is an error instead of a
    silent overwrite.
    """
    path = resolve_data_path(task.data_path, config_dir)
    sessions: dict[str, Session] = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if task.max_record is not None and i >= task.max_record:
                break
            if not line.strip():
                continue
            for key, value in json.loads(line).items():
                if key in sessions:
                    raise ValueError(f"{path}: duplicate session {key!r}")
                sessions[key] = parse_session(key, value, task.name)
    return sessions
