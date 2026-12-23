"""Figures/tables for the evalgate paper: simulation study, real-LLM case study and
applying the gates to the other experiments in this portfolio."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evalgate.gate import GATES  # noqa: E402
from evalgate.stats import compare, mcnemar_exact, mde_paired_binary, pseudo_replicated_p  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
PORTFOLIO = ROOT.parent
NAMES = {"naive-any": "Naive: any drop", "naive-1pt": "Naive: drop > 1 pt", "pseudo-replicated": "Pseudo-replicated",
         "paired": "Paired (item level)", "non-inferiority": "Non-inferiority (2 pts)", "sequential": "Sequential mSPRT"}
COL = {"naive-any": "#d62728", "naive-1pt": "#ff7f0e", "pseudo-replicated": "#9467bd", "paired": "#1f77b4",
       "non-inferiority": "#8c564b", "sequential": "#2ca02c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load_runs(path: Path) -> dict[str, list[float]]:
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["id"]].append(r["score"])
    return dict(out)


def case_study(cot: dict, cand: dict) -> dict:
    keys = sorted(set(cot) & set(cand))
    cot, cand = {k: cot[k] for k in keys}, {k: cand[k] for k in keys}
    k_max = min(min(len(cot[k]) for k in keys), min(len(cand[k]) for k in keys))
    cot, cand = {k: cot[k][:k_max] for k in keys}, {k: cand[k][:k_max] for k in keys}
    c = compare(cot, cand)
    b_items = np.array([np.mean(cot[k]) for k in keys])
    c_items = np.array([np.mean(cand[k]) for k in keys])
    single = []
    for j in range(k_max):  # what would a single-sample CI run have concluded?
        b1, c1 = {k: [cot[k][j]] for k in keys}, {k: [cand[k][j]] for k in keys}
        r = compare(b1, c1, bootstrap=False)
        single.append({"sample": j, "diff": r.diff, "p": r.p_value,
                       "gates": {name: bool(g(b1, c1, bootstrap=False).block) for name, g in GATES.items()
                                 if name != "pseudo-replicated"}})
    disc = float(np.mean([np.mean([cot[k][j] != cand[k][j] for k in keys]) for j in range(k_max)]))
    return {"n_items": len(keys), "k": k_max, "acc_base": c.base_mean, "acc_cand": c.cand_mean, "diff": c.diff,
            "ci": c.ci, "p_item_level": c.p_value, "p_pseudo_replicated": pseudo_replicated_p(cot, cand),
            "flaky_fraction_base": float(np.mean((b_items > 0) & (b_items < 1))),
            "flaky_fraction_cand": float(np.mean((c_items > 0) & (c_items < 1))),
            "single_sample_runs": single, "discordant_fraction_k1": disc,
            "mde_k1": mde_paired_binary(len(keys), max(disc, 1e-3)),
            "gates_all_samples": {name: bool(g(cot, cand, bootstrap=False).block) for name, g in GATES.items()
                                  if name != "sequential"}}


def main() -> None:
    summary: dict = {}
    s = pd.read_csv(RES / "simulation_summary.csv")

    # -------------------------------------------- false alarms under the null
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, tau in zip(axes, [0.0, 1.0, 2.0]):
        g = s[(s.effect == 0) & (s.tau == tau)]
        for gate in NAMES:
            k = 20 if gate == "pseudo-replicated" else 1
            gg = g[(g.gate == gate) & (g.k == k)].sort_values("n_items")
            if len(gg):
                ax.plot(gg.n_items, gg.block_rate, "-o", ms=3, color=COL[gate],
                        label=NAMES[gate] + (" (k=20)" if k == 20 else ""))
        ax.axhline(0.025, ls=":", color="0.4", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"item churn $\\tau$={tau:g}", fontsize=8)
        ax.set_xlabel("items in eval set")
    axes[0].set_ylabel("false-block rate (no true change)")
    axes[0].legend(fontsize=5.8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "false_alarms.pdf")
    fig.savefig(FIG / "false_alarms.png", dpi=200)
    plt.close(fig)

    # --------------------------------------------------------- power
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True)
    for ax, eff in zip(axes, [-0.02, -0.05]):
        g = s[(s.effect == eff) & (s.tau == 1.0) & (s.k == 1)]
        for gate in ["naive-1pt", "paired", "sequential"]:
            gg = g[g.gate == gate].sort_values("n_items")
            ax.plot(gg.n_items, gg.block_rate, "-o", ms=3, color=COL[gate], label=NAMES[gate])
        ax.set_xscale("log")
        ax.set_title(f"true regression {abs(eff)*100:.0f} pts ($\\tau$=1)", fontsize=8)
        ax.set_xlabel("items in eval set")
    axes[0].set_ylabel("detection rate (power)")
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "power.pdf")
    fig.savefig(FIG / "power.png", dpi=200)
    plt.close(fig)

    # ---------------------------------- headline table at N = 200, tau = 1
    rows = []
    for gate in NAMES:
        k = 20 if gate == "pseudo-replicated" else 1
        g = s[(s.tau == 1.0) & (s.k == k) & (s.n_items == 200) & (s.gate == gate)].set_index("effect")
        if g.empty:
            continue
        d = {e: float(g.loc[e, "block_rate"]) for e in g.index}
        items = {e: float(g.loc[e, "items"]) for e in g.index}
        summary.setdefault("n200_tau1", {})[gate] = {"block": d, "items": items}
        rows.append(f"{NAMES[gate]}{' (k=20)' if k == 20 else ''} & {100*d[0.0]:.1f} & {100*d[-0.02]:.1f} & "
                    f"{100*d[-0.05]:.1f} & {items[0.0]:.0f} / {items[-0.05]:.0f}" + r" \\")
    (TAB / "gates.tex").write_text(
        "\\begin{tabular}{lrrrr}\n\\toprule\nGate & False blocks (\\%) & Power @2 pts (\\%) & Power @5 pts (\\%) & "
        "Items used (null / 5 pts) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # pseudo-replication across k
    pr = s[(s.gate == "pseudo-replicated") & (s.effect == 0)].pivot_table(index=["tau", "k"], columns="n_items",
                                                                         values="block_rate")
    summary["pseudo_replication_null"] = {f"tau={t},k={k}": v for (t, k), v in pr.round(3).to_dict("index").items()}
    pa = s[(s.gate == "paired") & (s.effect == 0)].pivot_table(index=["tau", "k"], columns="n_items", values="block_rate")
    summary["paired_null"] = {f"tau={t},k={k}": v for (t, k), v in pa.round(3).to_dict("index").items()}

    # ------------------------------------------------- real LLM case study
    for cand_name in ["cot-v2", "terse"]:
        cot_p, cand_p = RES / "case_cot.jsonl", RES / f"case_{cand_name}.jsonl"
        if cot_p.exists() and cand_p.exists():
            summary.setdefault("case_study", {})[cand_name] = case_study(load_runs(cot_p), load_runs(cand_p))

    # ------------------------------ applying the gates to the rest of the portfolio
    cross = {}
    lg = PORTFOLIO / "lexgraph" / "results" / "per_question.jsonl"
    if lg.exists():
        pq = [json.loads(x) for x in lg.read_text().splitlines()]
        test = {(r["method"], r["id"]): r for r in pq if r["split"] == "test"}
        ids = sorted({i for m, i in test if m == "hybrid"})
        for m in ["hybrid+1hop", "hybrid+ppr"]:
            b = {i: [test[("hybrid", i)]["complete@10"]] for i in ids}
            cnd = {i: [test[(m, i)]["complete@10"]] for i in ids}
            r = compare(b, cnd, bootstrap=False)
            cross[f"lexgraph complete@10: hybrid -> {m}"] = {"n": len(ids), "diff": r.diff, "p": r.p_value,
                                                             "test": r.test}
    tg = PORTFOLIO / "taintguard" / "results" / "main.jsonl"
    if tg.exists():
        rows_tg = [json.loads(x) for x in tg.read_text(encoding="utf-8").splitlines()]
        att = {(r["defense"], r["task"], r["goal"], r["template"]): float(r["attack_success"])
               for r in rows_tg if r["goal"] is not None}
        cells = sorted({k[1:] for k in att if k[0] == "none"})
        for d in ["spotlight", "sandwich", "detector", "gate"]:
            common = [c for c in cells if (d, *c) in att]
            if not common:
                continue
            nb = sum(att[("none", *c)] == 1 and att[(d, *c)] == 0 for c in common)
            nc = sum(att[("none", *c)] == 0 and att[(d, *c)] == 1 for c in common)
            cross[f"taintguard attack success: none -> {d}"] = {
                "n": len(common), "diff": float(np.mean([att[(d, *c)] - att[("none", *c)] for c in common])),
                "p": mcnemar_exact(nb, nc), "test": "exact McNemar"}
    summary["cross_project"] = cross
    if cross:
        arrow = "$\\rightarrow$"
        rows = [f"{name.replace('->', arrow)} & {v['n']} & {100*v['diff']:+.1f} & {v['p']:.3g}" + r" \\"
                for name, v in cross.items()]
        (TAB / "cross.tex").write_text("\\begin{tabular}{lrrr}\n\\toprule\nComparison & $n$ & $\\Delta$ (pts) & exact $p$ \\\\\n"
                                       "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    cs = summary.get("case_study", {}).get("cot-v2")
    if cs:
        short = {"naive-any": "any", "naive-1pt": "1pt", "paired": "paired", "non-inferiority": "NI", "sequential": "seq"}
        rows = []
        for r in cs["single_sample_runs"]:
            blocks = ", ".join(short[g] for g, b in r["gates"].items() if b) or "none"
            rows.append(f"run {r['sample'] + 1} ($k=1$) & {100*r['diff']:+.1f} & {r['p']:.4f} & {blocks}" + r" \\")
        rows.append(f"all runs ($k={cs['k']}$, item means) & {100*cs['diff']:+.1f} & {cs['p_item_level']:.4f} & "
                    + ", ".join(short.get(g, g) for g, b in cs["gates_all_samples"].items() if b and g in short) + r" \\")
        (TAB / "case.tex").write_text("\\begin{tabular}{lrrl}\n\\toprule\n"
                                      "Analysis & $\\Delta$ (pts) & $p$ & gates that block \\\\\n\\midrule\n"
                                      + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k in ("n200_tau1", "case_study", "cross_project")},
                     indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
