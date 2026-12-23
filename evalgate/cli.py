"""Command-line gate for CI.

    python -m evalgate compare base.jsonl candidate.jsonl --gate paired --report report.md

Each JSONL line is ``{"id": <item id>, "score": <0/1 or [0,1]>}``; several lines with
the same id are repeated samples of that item. Exit code 1 means "block": a statistically
supported regression (or, for the non-inferiority gate, failure to rule one out).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .gate import GATES, Verdict
from .stats import compare, mde_paired


def load_runs(path: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])].append(float(r["score"]))
    return dict(out)


def report(base: dict, cand: dict, verdicts: list[Verdict], chosen: str) -> str:
    c = compare(base, cand)
    keys = sorted(set(base) & set(cand))
    b = np.array([np.mean(base[k]) for k in keys])
    d = np.array([np.mean(cand[k]) for k in keys]) - b
    p_disc = float(np.mean(d != 0)) if len(d) else 0.0
    mde = mde_paired(d)
    lines = [
        "## evalgate report",
        "",
        "| | base | candidate | difference (95% CI) | p | test |",
        "|---|---|---|---|---|---|",
        f"| score | {c.base_mean:.4f} | {c.cand_mean:.4f} | {c.diff:+.4f} [{c.ci[0]:+.4f}, {c.ci[1]:+.4f}] | "
        f"{c.p_value:.4f} | {c.test} |",
        "",
        f"- items: **{c.n_items}**, samples per item: {c.samples_per_item:g}, items that changed: {p_disc:.1%}, "
        f"items with non-deterministic outcomes: {c.flaky_items}",
        f"- with this many items and this much item-level variation, the smallest difference detectable with 80% power is about "
        f"**{mde:.3f}** ({mde * 100:.1f} points)",
        "",
        "| gate | verdict | detail |",
        "|---|---|---|",
    ]
    for v in verdicts:
        mark = "**block**" if v.block else "pass"
        star = " (enforced)" if v.gate.startswith(chosen) or chosen in v.gate else ""
        lines.append(f"| {v.gate}{star} | {mark} | {v.reason} |")
    worst = sorted(zip(keys, d), key=lambda t: t[1])[:5]
    if worst and worst[0][1] < 0:
        lines += ["", "Items that got worse: " + ", ".join(f"`{k}` ({x:+.2f})" for k, x in worst if x < 0)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalgate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cp = sub.add_parser("compare", help="compare two eval runs and gate on regressions")
    cp.add_argument("base", type=Path)
    cp.add_argument("candidate", type=Path)
    cp.add_argument("--gate", default="paired", choices=sorted(GATES))
    cp.add_argument("--margin", type=float, default=0.02, help="non-inferiority margin (absolute)")
    cp.add_argument("--report", type=Path, default=None, help="write a Markdown report (e.g. for a PR comment)")
    a = ap.parse_args(argv)

    base, cand = load_runs(a.base), load_runs(a.candidate)
    verdicts = [g(base, cand, margin=a.margin) for g in GATES.values()]
    chosen = next(v for name, v in zip(GATES, verdicts) if name == a.gate)
    text = report(base, cand, verdicts, chosen.gate)
    if a.report:
        a.report.write_text(text, encoding="utf-8")
    print(text)
    print(f"gate '{a.gate}': {'BLOCK' if chosen.block else 'PASS'} - {chosen.reason}")
    return 1 if chosen.block else 0


if __name__ == "__main__":
    sys.exit(main())
