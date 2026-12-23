"""Real-model case study: a "cost-saving" prompt change on generated arithmetic word problems.

Base prompt: step-by-step reasoning. Candidate prompt: answer only (shorter, cheaper).
Each item is sampled k times at temperature 0.7 with fixed seeds, which measures real
item churn and flakiness for the statistical analysis.

    python scripts/case_study_llm.py --n 120 --k 4
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {
    "cot": "Solve the problem step by step. End your reply with a final line of the form 'Answer: <number>'.\n\n{q}",
    "terse": "Solve the problem. Reply with only the final number and nothing else.\n\n{q}",
    # a realistic, small prompt edit: same instruction, reworded
    "cot-v2": "Work through this problem carefully, showing each calculation. Finish with a last line "
              "'Answer: <number>'.\n\n{q}",
}
NAMES = ["Amina", "Yanis", "Lea", "Karim", "Sofia", "Malik", "Ines", "Omar"]
ITEMS = ["apples", "notebooks", "bottles", "tickets", "boxes", "stickers"]


def make_problem(rng: random.Random) -> tuple[str, int]:
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    a, b, c, d = rng.randint(12, 90), rng.randint(2, 9), rng.randint(3, 12), rng.randint(2, 6)
    kind = rng.randrange(4)
    if kind == 0:
        q = (f"{name} has {a} {item}. {name} buys {b} packs of {c} {item} each, then gives away a quarter of all the "
             f"{item}, rounded down. How many {item} does {name} have left?")
        total = a + b * c
        ans = total - total // 4
    elif kind == 1:
        q = (f"A shop sells {item} for {b} euros each. {name} buys {c} of them and pays with a {(b * c // 50 + 1) * 50} "
             f"euro note. The shop gives a discount of {d} euros on the total. How much change does {name} receive?")
        ans = (b * c // 50 + 1) * 50 - (b * c - d)
    elif kind == 2:
        q = (f"{name} packs {a * d} {item} into boxes of {d}. {b} boxes are damaged and thrown away, and each remaining "
             f"box is sold for {c} euros. How many euros does {name} earn?")
        ans = (a - b) * c if a > b else 0
    else:
        q = (f"Every day {name} reads {c} pages. After {d} days {name} has {a} pages left in the first book and starts a "
             f"second book of {a + b * 10} pages after finishing the first. How many pages has {name} read in total "
             f"once both books are finished?")
        ans = c * d + a + a + b * 10
    return q, ans


def ask(prompt: str, seed: int, model: str) -> str:
    body = {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.7, "seed": seed, "num_ctx": 8192, "num_predict": 400}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):  # a stalled server (e.g. after the machine sleeps) should not end the run
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())["message"]["content"]
        except TimeoutError:
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def parse(text: str) -> int | None:
    m = re.findall(r"Answer:\s*\**\s*(-?[\d,]+)", text)
    nums = m or re.findall(r"-?\d[\d,]*", text)
    if not nums:
        return None
    try:
        return int(nums[-1].replace(",", ""))
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    a = ap.parse_args()
    rng = random.Random(2026)
    problems = [make_problem(rng) for _ in range(a.n)]
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    for variant, tpl in PROMPTS.items():
        path = out_dir / f"case_{variant}.jsonl"
        done = {(r["id"], r["sample"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
        with path.open("a", encoding="utf-8") as f:
            for i, (q, ans) in enumerate(problems):
                for s in range(a.k):
                    if (f"p{i:03d}", s) in done:
                        continue
                    text = ask(tpl.format(q=q), seed=s, model=a.model)
                    pred = parse(text)
                    f.write(json.dumps({"id": f"p{i:03d}", "sample": s, "score": float(pred == ans), "gold": ans,
                                        "pred": pred, "response": text[-300:]}, ensure_ascii=False) + "\n")
                    f.flush()
        print(variant, "done", flush=True)
    # example runs (all samples) for the demo gate in CI (base = step-by-step, candidate = reworded prompt)
    for variant, name in [("cot", "base"), ("cot-v2", "candidate")]:
        rows = [json.loads(x) for x in (out_dir / f"case_{variant}.jsonl").read_text().splitlines()]
        (ROOT / "examples" / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"id": r["id"], "sample": r["sample"], "score": r["score"]}) for r in rows) + "\n")


if __name__ == "__main__":
    main()
