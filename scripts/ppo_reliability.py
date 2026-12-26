"""Pure reliability metrics used to rank PPO checkpoints."""
from __future__ import annotations
from statistics import median, mean
from typing import Any, Iterable


def rollout_aligned_interval(transitions: int, rollout_size: int) -> int:
    """Round a positive transition count up to a complete PPO rollout."""
    return ((transitions + rollout_size - 1) // rollout_size) * rollout_size


def summarize_reliability_episodes(episodes: Iterable[dict[str, Any]]) -> dict[str, float]:
    rows = list(episodes)
    if not rows:
        raise ValueError("At least one evaluation episode is required.")
    n = len(rows)
    completed = [r for r in rows if bool(r.get("pass_completed", False))]
    completed_returns = [float(r["return"]) for r in completed]
    completed_productivity = [float(r.get("productivity_reward_sum", 0.0)) for r in completed]
    completed_volume = [float(r["nominal_removed_volume_mm3"]) for r in completed if "nominal_removed_volume_mm3" in r]
    def completed_median(key):
        return float(median(float(r[key]) for r in completed)) if completed and all(key in r for r in completed) else 0.0

    return {
        "median_completed_mrr_mm3_s": completed_median("mrr_mm3_s"),
        "median_completed_rms_w_m": completed_median("rms_w_m"),
        "median_completed_duration_s": completed_median("duration_s"),
        "n_episodes": float(n),
        "completed_episodes": float(len(completed)),
        "pass_completion_rate": float(len(completed) / n),
        "safety_termination_rate": float(sum(bool(r.get("safety_termination", False)) for r in rows) / n),
        "truncation_rate": float(sum(bool(r.get("truncated", False)) for r in rows) / n),
        "median_completed_return": float(median(completed_returns)) if completed_returns else 0.0,
        "median_completed_productivity": float(median(completed_productivity)) if completed_productivity else 0.0,
        "median_completed_volume_mm3": float(median(completed_volume)) if completed_volume else 0.0,
        "median_progress": float(median(float(r.get("final_progress", 0.0)) for r in rows)),
        "mean_return": float(mean(float(r["return"]) for r in rows)),
        "mean_max_displacement_m": float(mean(float(r.get("max_displacement_m", 0.0)) for r in rows)),
    }


def reliability_checkpoint_rank(metrics: dict[str, float], *, finishing: bool = False) -> tuple[float, ...]:
    """Compare reliability first, then physical outcomes for the control mode."""
    return (
        float(metrics["pass_completion_rate"]),
        -float(metrics["safety_termination_rate"]),
        -float(metrics["truncation_rate"]),
        -metrics.get("median_completed_rms_w_m", 0.0) if finishing else metrics["median_completed_volume_mm3"],
        -metrics.get("median_completed_duration_s", 0.0) if finishing else metrics.get("median_completed_mrr_mm3_s", 0.0),
        -metrics["mean_max_displacement_m"],
        float(metrics["median_progress"]),
        float(metrics["mean_return"]),
    )


