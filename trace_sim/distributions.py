import hashlib
import numpy as np


def stable_seed(key: str, base_seed: int = 0) -> int:
    """Deterministic 32-bit seed from a string key."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return (int(digest, 16) + base_seed) % (2**32 - 1)


def generate_poisson_arrivals(
    lambda_rate: float, num_sessions: int, seed: int | None = None
) -> np.ndarray:
    """Generate cumulative session arrival timestamps from a Poisson process."""
    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(scale=1.0 / lambda_rate, size=num_sessions)
    return np.cumsum(inter_arrivals)


def sample_inter_turn_wait(
    rng: np.random.Generator, mu: float, sigma: float
) -> float:
    """Sample wait time between turns from a lognormal distribution."""
    if mu == 0.0 and sigma == 0.0:
        return 0.0
    return float(rng.lognormal(mean=mu, sigma=sigma))