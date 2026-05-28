"""Core experiment runner — single config, deterministic."""
import time
import hashlib
import numpy as np
from functools import lru_cache

from .data import make_task, TaskData
from .method import CRISP
from .baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir,
    VectorRetrieval, SummaryMemory, RandomMemory,
)
from .metrics import evaluate

# Task cache: (task_name, N, d, seed, distractor_ratio, key_noise_sigma, updates_per_key)
_task_cache: dict = {}


# ---------------------------------------------------------------------------
# Method factory
# ---------------------------------------------------------------------------

def make_method(method_name: str, d: int, budget_floats: int, kappa: int, T: int, seed: int):
    """Instantiate a memory method by name."""
    if method_name == "oracle":
        return OracleMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "crisp_amp":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=True,
        )
    elif method_name == "crisp_1shot":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=0,
            use_cancellation=False, destructive_update=True,
        )
    elif method_name == "crisp_no_update":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=False,
        )
    elif method_name == "dense_vsa":
        return DenseVSA(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "sliding_window":
        return SlidingWindow(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "reservoir":
        return Reservoir(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "vector_retrieval":
        return VectorRetrieval(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "summary_memory":
        return SummaryMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "random_memory":
        return RandomMemory(d=d, budget_floats=budget_floats, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")


# ---------------------------------------------------------------------------
# Config hash for resumable sweeps
# ---------------------------------------------------------------------------

def config_hash(cfg: dict) -> str:
    """Deterministic 16-char hash from a config dict."""
    s = "|".join(f"{k}={v}" for k, v in sorted(cfg.items()))
    return hashlib.md5(s.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Single experiment runner
# ---------------------------------------------------------------------------

def run_one(
    task_name: str,
    method_name: str,
    N: int,
    d: int,
    budget_ratio: float,
    kappa: int,
    T: int,
    seed: int,
    distractor_ratio: float = 0.0,
    key_noise_sigma: float = 0.0,
    updates_per_key: int = 2,
    discrete_codebook: bool = False,
) -> dict:
    """
    Run one (task, method, params, seed) combination.
    Returns a flat dict of metrics + config info.
    """
    budget_floats = max(d, int(budget_ratio * 2 * d * N))

    # Build task (deterministic) — use cache to avoid re-embedding text
    task_key = (task_name, N, d, seed, distractor_ratio, key_noise_sigma, updates_per_key)
    if task_key not in _task_cache:
        _task_cache[task_key] = make_task(
            task_name,
            N=N,
            d=d,
            seed=seed,
            distractor_ratio=distractor_ratio,
            key_noise_sigma=key_noise_sigma,
            updates_per_key=updates_per_key,
        )
    task = _task_cache[task_key]

    # Build method
    mem = make_method(method_name, d, budget_floats, kappa, T, seed)

    # Write all facts
    t_write_start = time.perf_counter()
    for fact in task.facts:
        keyid, key_vec, val_vec, t_order = fact
        # Determine whether this is a first write or an update
        is_update = (
            task_name == "updates"
            and hasattr(mem, "_key_dir")
            and keyid in getattr(mem, "_key_dir", {})
        ) or (
            task_name == "updates"
            and hasattr(mem, "_store")
            and keyid in getattr(mem, "_store", {})
        ) or (
            task_name == "updates"
            and hasattr(mem, "_buf")
            and any(k == keyid for k, *_ in getattr(mem, "_buf", []))
        ) or (
            task_name == "updates"
            and hasattr(mem, "_slots")
            and any(k == keyid for k, *_ in getattr(mem, "_slots", []))
        )
        if is_update and task_name == "updates":
            mem.update(keyid, key_vec, val_vec)
        else:
            mem.write(keyid, key_vec, val_vec)
    write_time = time.perf_counter() - t_write_start

    # Set discrete codebook if requested (for ablation)
    if discrete_codebook and isinstance(mem, CRISP):
        # Build codebook from gold values
        gold_vals = np.stack(list(task.gold.values()))
        mem.value_codebook = gold_vals
        mem.discrete_codebook = True

    # Evaluate
    metrics = evaluate(mem, task, seed=seed)

    # Compute CRISP-specific load
    M = getattr(mem, "M", None)
    rho = (N * kappa / M) if M and M > 0 else float("nan")
    compression_ratio = (2 * d * N) / budget_floats if budget_floats > 0 else float("nan")

    return {
        "task": task_name,
        "method": method_name,
        "N": N,
        "d": d,
        "budget_ratio": budget_ratio,
        "budget_floats": budget_floats,
        "kappa": kappa,
        "T": T,
        "seed": seed,
        "distractor_ratio": distractor_ratio,
        "key_noise_sigma": key_noise_sigma,
        "rho": rho,
        "compression_ratio": compression_ratio,
        "write_time_s": write_time,
        "discrete_codebook": discrete_codebook,
        **metrics,
    }
