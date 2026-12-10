"""Aggregate LIBERO-PRO results from the per-episode trajectory pickles (run_libero_pro.sh output).

Works on partial runs (a shard that hit the walltime still leaves one pickle per finished episode). For
each (suite, task) the output directory with the most episodes is used, capped at --n-episodes, so
re-runs of a timed-out shard are not double counted.

Usage: python compute_libero_pro.py [--model vla_jepa] [--root ../eval_logs/libero_pro] [--md out.md]
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import pickle
import re
from collections import defaultdict

BASES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
PERTS = ["", "_swap", "_object", "_task", "_lan"]
LEVELS = [f"{a}{v}" for a in "xy" for v in ("0.1", "0.2", "0.3", "0.4", "0.5")]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h)))


def suite_result(root: str, model: str, suite: str, mj: str, cap: int):
    env_task = "libero_object_temp" if suite.startswith("libero_object_temp_") else suite
    per_task = {}
    for t in range(10):
        best = []
        for d in glob.glob(os.path.join(root, model, f"{suite}_{mj}*", "trajectories", f"{env_task}_{t}")):
            fs = sorted(glob.glob(os.path.join(d, "*.pkl")), key=lambda f: int(re.findall(r"(\d+)\.pkl$", f)[0]))
            if len(fs) > len(best):
                best = fs
        best = best[:cap]
        if best:
            per_task[t] = [bool(pickle.load(open(f, "rb"))["success"]) for f in best]
    k = sum(sum(v) for v in per_task.values())
    n = sum(len(v) for v in per_task.values())
    return {"k": k, "n": n, "tasks": len(per_task), "complete": sum(len(v) >= cap for v in per_task.values()),
            "per_task": {t: sum(v) / len(v) for t, v in per_task.items()}}


def fmt(r, cap):
    if r["n"] == 0:
        return "—"
    lo, hi = wilson(r["k"], r["n"])
    star = "" if r["complete"] == 10 else f" ({r['complete']}/10 task)"
    return f"{100 * r['k'] / r['n']:.1f} [{lo:.0f}–{hi:.0f}]{star}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vla_jepa")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), "..", "eval_logs", "libero_pro"))
    ap.add_argument("--mj", default="mj_3.3.2")
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    lines = [f"### LIBERO-PRO — {args.model} (success %, IC95 Wilson; {args.n_episodes} ep/task)", "",
             "| Suite | Originale | Swap (posizione) | Object | Task | Language |", "|---|---|---|---|---|---|"]
    for b in BASES:
        cells = [fmt(suite_result(args.root, args.model, b + p, args.mj, args.n_episodes), args.n_episodes) for p in PERTS]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    lines += ["", "**Posizione graduata (LIBERO-Object, solo il target, +7 cm per livello)**", "",
              "| Asse | +7 cm (0.1) | +14 cm (0.2) | +21 cm (0.3) | +28 cm (0.4) | +35 cm (0.5) |", "|---|---|---|---|---|---|"]
    for a in "xy":
        cells = [fmt(suite_result(args.root, args.model, f"libero_object_temp_{a}{v}", args.mj, args.n_episodes), args.n_episodes)
                 for v in ("0.1", "0.2", "0.3", "0.4", "0.5")]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if args.md:
        with open(args.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
