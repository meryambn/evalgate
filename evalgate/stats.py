"""Statistics for comparing two LLM evaluation runs on the same items.

The unit of analysis is the *item*. When each item is sampled several times
(temperature > 0), outcomes are averaged per item first; treating samples as
independent observations (pseudo-replication) understates uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as st
from scipy.special import betaln


# --------------------------------------------------------------------- basics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (base only) and c (candidate only)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * st.binom.cdf(min(b, c), n, 0.5)))


def paired_bootstrap(diff: np.ndarray, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


# ---------------------------------------------------------- item-level design
@dataclass
class Comparison:
    n_items: int
    base_mean: float
    cand_mean: float
    diff: float  # candidate - base
    ci: tuple[float, float]
    p_value: float
    test: str
    flaky_items: int = 0
    samples_per_item: float = 1.0


def item_means(outcomes: dict[str, list[float]]) -> dict[str, float]:
    return {k: float(np.mean(v)) for k, v in outcomes.items() if len(v)}


def compare(base: dict[str, list[float]], cand: dict[str, list[float]], alpha: float = 0.05,
            bootstrap: bool = True) -> Comparison:
    """Paired comparison on shared items. Binary single-sample data -> exact McNemar;
    otherwise a paired t-test on item means (with a bootstrap CI)."""
    keys = sorted(set(base) & set(cand))
    if not keys:
        raise ValueError("no shared items")
    b = np.array([np.mean(base[k]) for k in keys])
    c = np.array([np.mean(cand[k]) for k in keys])
    d = c - b
    k_samples = np.mean([len(base[k]) + len(cand[k]) for k in keys]) / 2
    flaky = int(sum(0 < np.mean(base[k]) < 1 or 0 < np.mean(cand[k]) < 1 for k in keys))
    binary_single = all(len(base[k]) == 1 and len(cand[k]) == 1 for k in keys) and set(np.unique(np.r_[b, c])) <= {0.0, 1.0}
    if binary_single:
        nb, nc = int(((b == 1) & (c == 0)).sum()), int(((b == 0) & (c == 1)).sum())
        p = mcnemar_exact(nb, nc)
        test = "exact McNemar"
    else:
        if np.allclose(d, d[0]):
            p = 1.0 if np.isclose(d[0], 0) else 0.0
        else:
            p = float(st.ttest_rel(c, b).pvalue)
        test = "paired t (item means)"
    ci = paired_bootstrap(d, alpha=alpha) if bootstrap else (float("nan"), float("nan"))
    return Comparison(len(keys), float(b.mean()), float(c.mean()), float(d.mean()), ci, p,
                      test, flaky, float(k_samples))


def pseudo_replicated_p(base: dict[str, list[float]], cand: dict[str, list[float]]) -> float:
    """The common mistake: run the suite k times and treat all N*k sample pairs as independent pairs.

    Repeated samples of the same item share that item's (changed) pass probability, so they are
    not independent; with item churn this test is anti-conservative and its false-alarm rate
    grows with k.
    """
    keys = sorted(set(base) & set(cand))
    xb = np.concatenate([np.asarray(base[k], float) for k in keys])
    xc = np.concatenate([np.asarray(cand[k], float) for k in keys])
    nb, nc = int(((xb == 1) & (xc == 0)).sum()), int(((xb == 0) & (xc == 1)).sum())
    return mcnemar_exact(nb, nc)


# --------------------------------------------------------------- planning
def mde_paired_binary(n: int, p_discordant: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable absolute difference for a paired binary comparison (normal approximation).

    With a fraction ``p_discordant`` of items flipping between runs, the variance of the
    per-item difference is about p_discordant / n.
    """
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return float(z * math.sqrt(p_discordant / n))


def mde_paired(diffs: np.ndarray, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable mean difference from observed per-item differences (any number of samples per item).

    For single binary samples this reduces to ``mde_paired_binary`` (the variance of a difference in
    {-1, 0, 1} is about the discordant fraction); with k samples per item it uses the observed spread of
    item-mean differences, which shrinks as k grows.
    """
    n = len(diffs)
    if n < 2:
        return float("nan")
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return float(z * float(np.std(diffs, ddof=1)) / math.sqrt(n))


def n_required(mde: float, p_discordant: float, alpha: float = 0.05, power: float = 0.8) -> int:
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return int(math.ceil(p_discordant * (z / mde) ** 2))


# ------------------------------------------------------ non-inferiority
def noninferior(diff: np.ndarray, margin: float, alpha: float = 0.05) -> tuple[bool, float]:
    """Candidate is non-inferior if the one-sided (1-alpha) t lower bound of mean(diff) exceeds -margin."""
    n = len(diff)
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    lo = float(np.mean(diff) - st.t.ppf(1 - alpha, max(n - 1, 1)) * sd / math.sqrt(n))
    return bool(lo > -margin), lo


# --------------------------------------------------- always-valid sequential test
class SequentialMcNemar:
    """Mixture sequential probability ratio test on discordant pairs (always-valid p-values).

    Among items where the two systems disagree, under H0 each disagreement favours the
    candidate with probability 1/2. With a Beta(a, a) mixture over that probability, the
    likelihood ratio after x candidate-wins out of m discordant items is

        LR = B(a + x, a + m - x) / B(a, a) / 0.5**m

    and p_t = min(1, 1 / max_s LR_s) is valid at any stopping time (Ville's inequality),
    so the evaluation can stop as soon as the evidence is decisive.
    """

    def __init__(self, a: float = 1.0, alpha: float = 0.05):
        self.a, self.alpha = a, alpha
        self.x = self.m = self.n = 0
        self.max_lr = 1.0

    def update(self, base_pass: float, cand_pass: float) -> None:
        self.n += 1
        if base_pass != cand_pass:
            self.m += 1
            self.x += int(cand_pass > base_pass)
            log_lr = betaln(self.a + self.x, self.a + self.m - self.x) - betaln(self.a, self.a) + self.m * math.log(2)
            self.max_lr = max(self.max_lr, math.exp(min(log_lr, 700)))

    @property
    def p_value(self) -> float:
        return min(1.0, 1.0 / self.max_lr)

    @property
    def decided(self) -> bool:
        return self.p_value <= self.alpha

    @property
    def direction(self) -> int:
        return 0 if self.m == 0 else (1 if self.x * 2 > self.m else (-1 if self.x * 2 < self.m else 0))
