import json

import numpy as np
import pytest

from evalgate.cli import main
from evalgate.gate import GATES, paired, sequential
from evalgate.simulate import ItemModel, calibrate_delta, simulate_runs
from evalgate.stats import (
    SequentialMcNemar,
    compare,
    mcnemar_exact,
    mde_paired_binary,
    n_required,
    noninferior,
    pseudo_replicated_p,
    wilson,
)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 * 0.5**10)


def test_wilson_contains_point_estimate():
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi and 0 <= lo and hi <= 1


def test_mde_and_sample_size_are_inverse():
    n = n_required(0.03, 0.2)
    assert mde_paired_binary(n, 0.2) <= 0.03 + 1e-9
    assert mde_paired_binary(n - 50, 0.2) > 0.03


def test_compare_binary_uses_mcnemar_and_item_means_otherwise():
    base = {f"i{i}": [1.0] for i in range(100)}
    cand = {f"i{i}": [0.0 if i < 20 else 1.0] for i in range(100)}
    c = compare(base, cand)
    assert c.test == "exact McNemar" and c.diff == pytest.approx(-0.2) and c.p_value < 1e-4
    base5 = {k: [1.0, 1.0, 0.0] for k in base}
    c5 = compare(base5, base5)
    assert c5.test.startswith("paired t") and c5.p_value == 1.0


def test_noninferiority():
    rng = np.random.default_rng(0)
    assert noninferior(rng.normal(0.0, 0.1, 2000), margin=0.02)[0]
    assert not noninferior(rng.normal(-0.05, 0.1, 2000), margin=0.02)[0]


def test_sequential_test_detects_clear_regression_early():
    t = SequentialMcNemar()
    for _ in range(40):
        t.update(1.0, 0.0)
    assert t.decided and t.direction == -1 and t.m == t.n


def test_sequential_is_always_valid_under_null():
    rng = np.random.default_rng(1)
    false_alarms = 0
    for _ in range(400):
        t = SequentialMcNemar()
        for _ in range(500):
            t.update(float(rng.random() < 0.7), float(rng.random() < 0.7))
            if t.decided:
                false_alarms += 1
                break
    assert false_alarms / 400 <= 0.07  # alpha = 0.05 with Monte Carlo slack


def test_calibrated_null_keeps_expected_accuracy():
    from scipy.special import expit, logit
    m = ItemModel()
    d = calibrate_delta(m, tau=1.5, effect=0.0)
    rng = np.random.default_rng(3)
    p = m.sample(200_000, rng)
    q = expit(logit(p) + d + 1.5 * rng.normal(size=len(p)))
    assert abs(q.mean() - p.mean()) < 0.003


def test_pseudo_replication_inflates_false_alarms_under_churn():
    rng = np.random.default_rng(7)
    d = calibrate_delta(ItemModel(), tau=2.0, effect=0.0)
    fa_pseudo = fa_paired = 0
    for _ in range(150):
        b, c = simulate_runs(200, 20, 0.0, 2.0, rng, delta=d)
        fa_pseudo += pseudo_replicated_p(b, c) < 0.05
        fa_paired += compare(b, c, bootstrap=False).p_value < 0.05
    assert fa_pseudo > 2 * fa_paired


def test_gates_and_cli(tmp_path):
    base = {f"q{i}": [1.0 if i % 3 else 0.0] for i in range(300)}
    cand = {k: [0.0] if int(k[1:]) < 60 else v for k, v in base.items()}
    assert paired(base, cand).block and sequential(base, cand).block
    assert set(GATES) >= {"naive-any", "paired", "non-inferiority", "sequential", "pseudo-replicated"}
    pb, pc = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    pb.write_text("\n".join(json.dumps({"id": k, "score": v[0]}) for k, v in base.items()))
    pc.write_text("\n".join(json.dumps({"id": k, "score": v[0]}) for k, v in cand.items()))
    rep = tmp_path / "r.md"
    assert main(["compare", str(pb), str(pc), "--report", str(rep)]) == 1
    assert main(["compare", str(pb), str(pb)]) == 0
    assert "evalgate report" in rep.read_text()


def test_mde_from_item_differences_matches_binary_formula_and_shrinks_with_samples():
    from evalgate.stats import mde_paired

    rng = np.random.default_rng(0)
    d1 = rng.choice([-1.0, 0.0, 1.0], p=[0.1, 0.8, 0.1], size=400)  # single binary samples, 20% discordant
    assert abs(mde_paired(d1) - mde_paired_binary(400, 0.2)) < 0.01
    d4 = rng.choice([-0.25, 0.0, 0.25], p=[0.1, 0.8, 0.1], size=400)  # averaging samples shrinks differences
    assert mde_paired(d4) < mde_paired(d1)
