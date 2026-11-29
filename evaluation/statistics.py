"""Statistical rigor utilities: bootstrap CIs, Wilson CI, Holm-Bonferroni, effect sizes, KM log-rank."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using 10,000-resample percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) using Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def cohens_d_paired(before: Sequence[float], after: Sequence[float]) -> float:
    """Compute Cohen's d for paired samples (after - before)."""
    diffs = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if diffs.size < 2:
        return 0.0
    sd = float(diffs.std(ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(diffs.mean())) < 1e-12 else math.copysign(10.0, float(diffs.mean()))
    return float(diffs.mean() / sd)


def paired_significance(before: Sequence[float], after: Sequence[float]) -> tuple[float, float]:
    """Return (p_value, cohens_d) for paired comparison."""
    b = np.asarray(before, dtype=float)
    a = np.asarray(after, dtype=float)
    if b.size < 2:
        return 1.0, 0.0
    diffs = a - b
    if np.allclose(diffs, diffs[0]):
        p_val = 0.0 if abs(float(diffs[0])) > 1e-9 else 1.0
    else:
        _, p_val = stats.ttest_rel(a, b)
        p_val = float(p_val) if not math.isnan(float(p_val)) else 1.0
    return p_val, cohens_d_paired(b, a)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def kaplan_meier_logrank(
    times_a: Sequence[float],
    events_a: Sequence[int],
    times_b: Sequence[float],
    events_b: Sequence[int],
) -> float:
    """Compute two-sample log-rank test p-value for time-to-MDE survival."""
    t_a = np.asarray(times_a, dtype=float)
    e_a = np.asarray(events_a, dtype=int)
    t_b = np.asarray(times_b, dtype=float)
    e_b = np.asarray(events_b, dtype=int)

    unique_times = np.sort(np.unique(np.concatenate([t_a[e_a == 1], t_b[e_b == 1]])))
    if unique_times.size == 0:
        return 1.0

    obs_a = 0.0
    exp_a = 0.0
    var_a = 0.0
    for t in unique_times:
        n_a = float(np.sum(t_a >= t))
        n_b = float(np.sum(t_b >= t))
        n_tot = n_a + n_b
        if n_tot <= 1.0:
            continue
        d_a = float(np.sum((t_a == t) & (e_a == 1)))
        d_b = float(np.sum((t_b == t) & (e_b == 1)))
        d_tot = d_a + d_b
        obs_a += d_a
        e_val = d_tot * (n_a / n_tot)
        exp_a += e_val
        var_a += (n_a * n_b * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))

    if var_a <= 1e-12:
        return 1.0
    chi2 = ((obs_a - exp_a) ** 2) / var_a
    return float(stats.chi2.sf(chi2, df=1))
