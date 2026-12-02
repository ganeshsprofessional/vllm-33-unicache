from dataclasses import dataclass


@dataclass
class TaskConfig:
    name: str
    task_id: int
    data_path: str
    lambda_rate: float
    mu: float = 0.0
    sigma: float = 0.0
    max_trace_duration: float = -1.0
    seed: int = 42
    max_record: int = -1


@dataclass
class TraceEvent:
    request_id: str
    session_id: str
    turn_id: int
    task_name: str
    prompt: str
    max_tokens: int


@dataclass
class RequestResult:
    request_id: str
    session_id: str
    turn_id: int
    due_time: float
    admit_time: float
    finish_time: float
    latency_s: float
    output_text: str