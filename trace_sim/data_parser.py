import json
import logging
import yaml

from trace_sim.types import TaskConfig

logger = logging.getLogger("trace_sim.data_parser")


def load_task_configs(yaml_path: str) -> list[TaskConfig]:
    """Load task definitions from a YAML config file."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)["tasks"]

    configs = [
        TaskConfig(
            name=t["name"],
            task_id=int(t["task_id"]),
            data_path=t["data_path"],
            lambda_rate=float(t["lambda_rate"]),
            mu=float(t.get("mu", 0.0)),
            sigma=float(t.get("sigma", 0.0)),
            max_trace_duration=float(t.get("max_trace_duration", -1.0)),
            seed=int(t.get("seed", 42)),
            max_record=int(t.get("max_record", -1)),
        )
        for t in raw
    ]
    logger.info("Loaded %d task config(s) from %s", len(configs), yaml_path)
    return configs


def load_sessions(data_path: str, max_record: int = -1) -> list[dict]:
    """
    Parse JSONL session records.
    Supports both wrapped format `{"session_key": {"id": ..., "num_turns": ...}}`
    and flat format `{"id": ..., "num_turns": ...}`.
    """
    sessions: list[dict] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "id" in obj and "num_turns" in obj:
                session = obj
            else:
                session = next(iter(obj.values()))
            sessions.append(session)
            if max_record > 0 and len(sessions) >= max_record:
                break

    logger.info("Loaded %d session(s) from %s", len(sessions), data_path)
    return sessions