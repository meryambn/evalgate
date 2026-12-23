"""Regression gates: decide whether a candidate change should be blocked.

Each gate sees per-item outcomes of the base and candidate runs
(``{item_id: [outcome, ...]}`` with outcomes in [0, 1]) and returns a
``Verdict``. Gates are deliberately simple so that they can be audited.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .stats import SequentialMcNemar, compare, noninferior, pseudo_replicated_p


@dataclass
class Verdict:
    gate: str
    block: bool
    reason: str
    items_used: int
    details: dict = field(default_factory=dict)


def _means(base, cand):
    keys = sorted(set(base) & set(cand))
    b = np.array([np.mean(base[k]) for k in keys])
    c = np.array([np.mean(cand[k]) for k in keys])
    return keys, b, c


def naive_threshold(base, cand, threshold: float = 0.0) -> Verdict:
    keys, b, c = _means(base, cand)
    drop = b.mean() - c.mean()
    return Verdict(f"naive(>{threshold:g})", bool(drop > threshold), f"score changed by {-drop:+.4f}", len(keys))


def pseudo_replicated(base, cand, alpha: float = 0.05) -> Verdict:
    keys, b, c = _means(base, cand)
    p = pseudo_replicated_p(base, cand)
    return Verdict("McNemar on all sample pairs (pseudo-replicated)", bool(c.mean() < b.mean() and p < alpha),
                   f"p={p:.4f}", len(keys), {"p": p})


def paired(base, cand, alpha: float = 0.05, bootstrap: bool = True) -> Verdict:
    r = compare(base, cand, alpha=alpha, bootstrap=bootstrap)
    return Verdict(f"paired ({r.test})", bool(r.diff < 0 and r.p_value < alpha),
                   f"diff={r.diff:+.4f} CI=[{r.ci[0]:+.4f},{r.ci[1]:+.4f}] p={r.p_value:.4f}", r.n_items,
                   {"p": r.p_value, "diff": r.diff, "ci": r.ci})


def non_inferiority(base, cand, margin: float = 0.02, alpha: float = 0.05) -> Verdict:
    keys, b, c = _means(base, cand)
    ok, lo = noninferior(c - b, margin, alpha=alpha)
    return Verdict(f"non-inferiority(margin={margin:g})", not ok,
                   f"one-sided lower bound {lo:+.4f} {'>' if ok else '<='} -{margin:g}", len(keys), {"lower": lo})


def sequential(base, cand, alpha: float = 0.05, order: list[str] | None = None, a: float = 1.0) -> Verdict:
    """Evaluate items one by one (in ``order``) and stop as soon as the always-valid test decides."""
    keys = order or sorted(set(base) & set(cand))
    test = SequentialMcNemar(a=a, alpha=alpha)
    for k in keys:
        test.update(float(np.mean(base[k]) >= 0.5), float(np.mean(cand[k]) >= 0.5))
        if test.decided:
            break
    block = test.decided and test.direction < 0
    return Verdict("sequential mSPRT", block, f"p={test.p_value:.4f} after {test.n} items ({test.m} discordant)",
                   test.n, {"p": test.p_value, "direction": test.direction})


GATES = {
    "naive-any": lambda b, c, **kw: naive_threshold(b, c, 0.0),
    "naive-1pt": lambda b, c, **kw: naive_threshold(b, c, 0.01),
    "pseudo-replicated": lambda b, c, **kw: pseudo_replicated(b, c),
    "paired": lambda b, c, bootstrap=True, **kw: paired(b, c, bootstrap=bootstrap),
    "non-inferiority": lambda b, c, margin=0.02, **kw: non_inferiority(b, c, margin),
    "sequential": lambda b, c, order=None, **kw: sequential(b, c, order=order),
}
