"""Monte Carlo model of LLM evaluation runs, used to measure gate error rates.

Items have heterogeneous base pass probabilities (a mixture of easy, hard and
uncertain items). A candidate change shifts every item's logit by an
item-specific amount ``Delta_i ~ N(delta, tau^2)``: with ``tau > 0`` some items
get better and others worse even when the *expected* accuracy is unchanged
(item churn, typical of prompt edits). ``delta`` is calibrated so that the
expected accuracy over the item population changes by exactly ``effect``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit


@dataclass(frozen=True)
class ItemModel:
    w_easy: float = 0.55
    w_hard: float = 0.20  # remaining mass is "uncertain" items
    easy: tuple[float, float] = (12.0, 1.0)
    hard: tuple[float, float] = (1.0, 8.0)
    mid: tuple[float, float] = (2.0, 2.0)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        u = rng.random(n)
        p = np.where(u < self.w_easy, rng.beta(*self.easy, n),
                     np.where(u < self.w_easy + self.w_hard, rng.beta(*self.hard, n), rng.beta(*self.mid, n)))
        return np.clip(p, 1e-4, 1 - 1e-4)


def calibrate_delta(model: ItemModel, tau: float, effect: float, n_mc: int = 400_000, seed: int = 123) -> float:
    """Solve E[expit(logit p + delta + tau z)] - E[p] = effect by bisection."""
    rng = np.random.default_rng(seed)
    p = model.sample(n_mc, rng)
    z = rng.normal(size=n_mc)
    target = p.mean() + effect
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(logit(p) + mid + tau * z).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate_runs(n_items: int, k: int, effect: float, tau: float, rng: np.random.Generator,
                  model: ItemModel = ItemModel(), delta: float | None = None):
    """One base run and one candidate run: dicts item -> list of k binary outcomes."""
    if delta is None:
        delta = calibrate_delta(model, tau, effect)
    p = model.sample(n_items, rng)
    q = expit(logit(p) + delta + tau * rng.normal(size=n_items))
    xb = (rng.random((n_items, k)) < p[:, None]).astype(float)
    xc = (rng.random((n_items, k)) < q[:, None]).astype(float)
    base = {f"i{i}": list(xb[i]) for i in range(n_items)}
    cand = {f"i{i}": list(xc[i]) for i in range(n_items)}
    return base, cand
