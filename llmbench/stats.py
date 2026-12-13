"""Bootstrap confidence intervals (stdlib + numpy only)."""
from __future__ import annotations

import numpy as np


def mean_ci(scores: list[float], groups: list[str] | None = None, n_boot: int = 2000,
            seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean with a percentile-bootstrap CI.

    `groups` (e.g. the question id for repeated samples) makes the bootstrap resample whole
    questions, so 4 repeats of one question are not treated as 4 independent data points.
    """
    if not scores:
        return float("nan"), float("nan"), float("nan")
    x = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(x), size=(n_boot, len(x)))
        boots = x[idx].mean(axis=1)
    else:
        uniq = {g: i for i, g in enumerate(dict.fromkeys(groups))}
        gid = np.array([uniq[g] for g in groups])
        sums = np.bincount(gid, weights=x)
        cnts = np.bincount(gid).astype(float)
        pick = rng.integers(0, len(sums), size=(n_boot, len(sums)))
        boots = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_delta_ci(a: dict[str, float], b: dict[str, float], n_boot: int = 2000, seed: int = 0,
                    alpha: float = 0.05) -> tuple[float, float, float, int] | None:
    """Mean(b - a) over shared sample ids with a paired bootstrap CI. None if too few shared ids."""
    ids = sorted(set(a) & set(b))
    if len(ids) < 10:
        return None
    # group repeats ("qid#r") by question
    groups = [i.split("#", 1)[0] for i in ids]
    d = [b[i] - a[i] for i in ids]
    m, lo, hi = mean_ci(d, groups, n_boot=n_boot, seed=seed, alpha=alpha)
    return m, lo, hi, len(ids)
