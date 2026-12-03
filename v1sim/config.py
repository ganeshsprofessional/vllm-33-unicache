"""Simulator configuration and v0-format task configs."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from v1sim.timing import TimingModel

REPO_ROOT = Path(__file__).resolve().parent.parent
UNICACHE_ROOT = REPO_ROOT / "UniCache"
DEFAULT_MODEL = UNICACHE_ROOT / "models" / "Llama-3.2-1B-Instruct"
# User requirement (2026-12-03): block sizes are multiples of 32.
BLOCK_SIZE_MULTIPLE = 32


@dataclass(frozen=True)
class TaskSpec:
    """One task of a v0 `tasks_config.yaml` (doc 02 §5)."""

    name: str
    task_id: int
    data_path: str
    lambda_rate: float
    mu: float
    sigma: float
    max_trace_duration: float
    seed: int
    max_record: int | None
    task_type: str | None = None


def resolve_data_path(data_path: str, config_dir: Path | None = None) -> Path:
    """Resolves a v0 `data_path` against the repo, `UniCache/` or the config.

    v0 configs use paths relative to `UniCache/` (e.g. `./demo/...`).

    Raises:
        FileNotFoundError: If no candidate exists.

    """
    p = Path(data_path)
    if p.is_absolute():
        candidates = [p]
    else:
        candidates = [REPO_ROOT / p, UNICACHE_ROOT / p]
        if config_dir is not None:
            candidates.append(config_dir / p)
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        f"{data_path!r} not found; tried {[str(c) for c in candidates]}"
    )


def load_tasks(path: str | Path) -> list[TaskSpec]:
    """Loads the `tasks` list of a v0 task config.

    Raises:
        ValueError: On unknown or missing keys, or duplicate names/ids.

    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict) or "tasks" not in raw:
        raise ValueError(f"{path}: expected a mapping with a 'tasks' list")
    allowed = {f.name for f in dataclasses.fields(TaskSpec)}
    required = {
        f.name for f in dataclasses.fields(TaskSpec) if f.default is dataclasses.MISSING
    }
    tasks = []
    for entry in raw["tasks"]:
        unknown = set(entry) - allowed
        missing = required - set(entry)
        if unknown or missing:
            raise ValueError(
                f"{path}: task {entry.get('name')!r} has unknown keys "
                f"{sorted(unknown)} and missing keys {sorted(missing)}"
            )
        tasks.append(TaskSpec(**entry))
    if len({t.name for t in tasks}) != len(tasks):
        raise ValueError(f"{path}: duplicate task names")
    if len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError(f"{path}: duplicate task ids")
    return tasks


@dataclass
class SimConfig:
    """Everything one simulator run needs (doc 03 §4.10)."""

    num_blocks: int
    task_config: str | None = None
    block_size: int = 32
    max_num_seqs: int = 32
    max_model_len: int = 131072
    chunked_prefill: bool = False
    timing: TimingModel = field(default_factory=TimingModel)
    model: str = str(DEFAULT_MODEL)
    output_dir: str = "results"
    policy: str = "lru"

    def __post_init__(self) -> None:
        if self.block_size <= 0 or self.block_size % BLOCK_SIZE_MULTIPLE:
            raise ValueError(
                f"block_size must be a positive multiple of "
                f"{BLOCK_SIZE_MULTIPLE}, got {self.block_size}"
            )
        if self.num_blocks < 2:
            raise ValueError("num_blocks must be at least 2 (one is the null block)")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["timing"] = self.timing.to_dict()
        return d
