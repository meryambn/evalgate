# evalgate — Is It a Regression or Is It Noise?

**Statistically valid gates for LLM evaluations in CI**, with a Monte Carlo study, a real-model case study, a library, a CLI and a GitHub Action.

📄 Paper: [`paper/evalgate.pdf`](paper/evalgate.pdf) · Code: MIT

Teams run an eval suite on every pull request and block the PR if the score goes down. With stochastic outputs, a few hundred items and prompt edits that help some items while hurting others, that rule is mostly noise. `evalgate` measures how often each decision rule is wrong and implements the ones that aren't.

## Key findings

Simulation: 180 configurations × 1,000 replications. Suites have 50–1,000 items, 1–20 samples per item, and three levels of item-level churn.

| Gate (N = 200 items, churn τ = 1) | False blocks | Power @ 2 pts | Power @ 5 pts |
|---|---:|---:|---:|
| Naive: block on any drop | 45.9 % | 69.1 % | 91.3 % |
| Naive: drop > 1 pt | 40.2 % | 62.4 % | 88.6 % |
| Pseudo-replicated McNemar (k = 20) | 9.9 % | 66.5 % | 99.8 % |
| **Paired, item level** | **1.6 %** | 6.3 % | 27.6 % |
| Non-inferiority (2-pt margin) | 86.1 % | 94.6 % | 99.2 % |
| Sequential mSPRT (always valid) | 1.3 % | 2.1 % | 12.0 % |

- **"Block on any drop" is a coin flip.** It blocks 43–53 % of changes that have no effect, at every suite size.
- **Pseudo-replication gets worse with more compute.** Treating N·k repeated samples as independent pairs inflates false blocks to 8–21 % under item churn, and more repeats make it worse.
- **The item-level paired test is valid everywhere** (≤ 3.1 % false blocks in all 45 null configurations). But it is honest about power: 200 single-sample items detect a true 2-point regression only 6 % of the time. Every decision should therefore report the suite's **minimum detectable effect**.
- **Repeats help when analysed per item.** Power against a 2-point regression goes 6 % → 20 % → 39 % for k = 1, 5, 20.
- **Real model (Qwen2.5-7B, 120 problems, 4 runs).** A reworded prompt is a real 6-point regression (p = 0.001). Single runs disagree: they show −14, +9, −5 and −14 points. The cause is a **fixed sampling seed shared by all items**, which correlates a whole run: run-to-run SD is 5.6 points against 2.4 expected (Cochran's Q p < 0.002). Derive seeds per item and analyse item means over several runs.

![false alarms](paper/figures/false_alarms.png)

## Use it

```bash
pip install -e .
python -m evalgate compare base.jsonl candidate.jsonl --gate paired --report report.md   # exit code 1 = block
```

Input is JSONL with one line per item and sample: `{"id": "q17", "sample": 0, "score": 1}`. The report gives:

- the paired difference with a bootstrap CI;
- the items that flipped;
- the flaky items;
- the minimum detectable effect at 80 % power;
- the verdict of every gate.

Gates: `paired` (default), `non-inferiority --margin 0.02`, `sequential`, and the naive and pseudo-replicated gates for comparison.

As a GitHub Action:

```yaml
- uses: meryambn/evalgate@main
  with:
    base: evals/main.jsonl
    candidate: evals/pr.jsonl
    gate: paired
```

The report is written to the job summary. This repository's own CI uses the action on the case-study runs ([`examples/`](examples/)) and checks that the real regression is blocked.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/run_simulations.py --reps 1000 --workers 16   # results/simulations.csv.gz
python scripts/case_study_llm.py --n 120 --k 4              # needs a local Ollama server with qwen2.5:7b-instruct
python scripts/make_figures.py                              # tables, figures, results/summary.json
pytest -q
```

## Repository layout

```
evalgate/stats.py      Wilson, exact McNemar, paired bootstrap, MDE / sample size, non-inferiority, mixture SPRT
evalgate/gate.py       the six gates
evalgate/simulate.py   item model with heterogeneous difficulty, churn and repeated sampling
evalgate/cli.py        command line + Markdown report;  action.yml: composite GitHub Action
scripts/               simulation study, real-model case study, figures
paper/                 LaTeX source and compiled PDF
```

## Citation

```bibtex
@misc{benalia2026evalgate,
  title  = {Is It a Regression or Is It Noise? Statistically Valid Gates for LLM Evaluations in Continuous Integration},
  author = {Benalia, Meriem},
  year   = {2026},
  url    = {https://github.com/meryambn/evalgate}
}
```
