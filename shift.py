"""Does GRPO's lead over SFT survive mazes with a shape it never trained on?

Eight trained seeds of each model, their single best action every step, on 1,000 mazes of each new
layout in posttrain/layouts.py and 1,000 fresh mazes of the training kind. Nothing is trained on the
new layouts.

Predictions, written before any trained model saw a new layout. Leads are in points of success,
averaged over the three layouts, with a 95% interval over the 8 seeds:

  S1  GRPO still leads SFT by at least 5 points, with the interval above 0. Refuted under 2 points.
  S2  That lead is smaller than on the training kind of maze, with the interval of the difference
      above 0. Refuted if the interval is below 0.
  S3  GRPO beats DPO on the new layouts, with the interval above 0. Refuted if it's below 0.

  for s in 3 4 5 6 7; do python train.py --core --seed $s --threads 2; done
  python shift.py --register   lock the predictions and code in
  python shift.py --run        writes results/shift.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from posttrain.evals import make_levels, rollout
from posttrain.layouts import LAYOUTS, make_layouts
from posttrain.model import Policy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FILES = ["shift.py", "posttrain/layouts.py", "posttrain/env.py", "posttrain/evals.py", "train.py"]
MODELS = ["sft", "grpo", "dpo"]
SEEDS = range(8)
N = 1000
T95 = {3: 4.303, 8: 2.365}   # Student's t, n - 1 degrees of freedom


def level_sets(n=N):
    return {"training kind": make_levels(n, seed=30_003), **{k: make_layouts(n, 40_004 + i, k) for i, k in enumerate(LAYOUTS)}}


def interval(x):
    x = np.asarray(x, float)
    h = T95[len(x)] * x.std(ddof=1) / len(x) ** 0.5
    return float(x.mean()), [float(x.mean() - h), float(x.mean() + h)]


def judge(scores):
    """scores[model][level set] = success of each seed, 0 to 1."""
    new = {m: np.mean([scores[m][k] for k in LAYOUTS], 0) * 100 for m in MODELS}
    old = {m: np.asarray(scores[m]["training kind"]) * 100 for m in MODELS}
    lead, shrink, dpo = new["grpo"] - new["sft"], (old["grpo"] - old["sft"]) - (new["grpo"] - new["sft"]), new["grpo"] - new["dpo"]
    (m1, c1), (m2, c2), (m3, c3) = map(interval, (lead, shrink, dpo))
    side = lambda c: "supported" if c[0] > 0 else "refuted" if c[1] < 0 else "can't tell"
    return {"S1": {"points": m1, "ci": c1, "verdict": "supported" if m1 >= 5 and c1[0] > 0 else "refuted" if m1 < 2 else "can't tell"},
            "S2": {"points": m2, "ci": c2, "verdict": side(c2)}, "S3": {"points": m3, "ci": c3, "verdict": side(c3)}}


def digest():
    h = hashlib.sha256()
    for f in FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    note = OUT / "shift-registered.txt"
    if a.register:
        if (OUT / "shift.json").exists():
            raise SystemExit("already run; too late to register")
        note.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {digest()}  {' + '.join(FILES)}\n")
        print(note.read_text())
    if a.run:
        if digest() not in note.read_text():
            raise SystemExit("a file changed after registering")
        torch.set_num_threads(2)
        sets, scores = level_sets(), {m: {} for m in MODELS}
        for m in MODELS:
            for s in SEEDS:
                p = Policy()
                p.load_state_dict(torch.load(ROOT / f"runs/seed{s}/{m}.pt"))
                p.eval()
                for k, lv in sets.items():
                    scores[m].setdefault(k, []).append(float(rollout(p, lv, greedy=True)["success"].mean()))
            print(m, {k: round(float(np.mean(v)), 3) for k, v in scores[m].items()}, flush=True)
        res = {"levels_per_set": N, "success_by_seed": scores, **judge(scores)}
        (OUT / "shift.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: res[k] for k in ("S1", "S2", "S3")}, indent=1))


if __name__ == "__main__":
    main()
