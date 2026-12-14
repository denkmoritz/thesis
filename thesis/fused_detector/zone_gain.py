"""
Does the zone help? Every fused run (three seeds) against the no-zone run; a scene counts as a gain
if the zone run's worst seed beats the no-zone run's best seed.

Output: results/fused_detector/zone_gain/scores.json (scores_noignore.json with --no-ignore)
Run: python -m thesis.fused_detector.zone_gain [--no-ignore]
"""

import json
import os
import sys

import numpy as np

from thesis.common.scoring import load_dir, evaluate
from thesis.zones.final_zones import SCENES
from thesis.fused_detector.score_zone_sources import GT, IGNORE, found_right

RUNS = {"nozone": "results/runs/m3/m3_{s}_nozone{k}/labels",
        "A human": "results/runs/m3/m3_{s}_A{k}/labels",
        "B2 human": "results/runs/m3/m3_{s}_B2{k}/labels",
        "nogrey human": "results/runs/m3/m3_{s}_nogrey{k}/labels",
        "A auto": "results/runs/m3d/m3d_{s}_A{k}/labels",
        "B2 auto": "results/runs/m3d/m3d_{s}_B2{k}/labels",
        "A track": "results/runs/m3t/m3t_{s}_A{k}/labels",
        "B2 track": "results/runs/m3t/m3t_{s}_B2{k}/labels",
        "A v8l": "results/runs/m3v8/m3v8_{s}_A{k}/labels",
        "B2 v8l": "results/runs/m3v8/m3v8_{s}_B2{k}/labels",
        # robustness check: same chain, zones from YOLOv8l DVS seeds 1 and 2 (train_fused_yolov8l_dvs_seeds.slurm)
        "B2 v8l d1": "results/runs/m3v8dvs/m3v8d1_{s}_B2{k}/labels",
        "B2 v8l d2": "results/runs/m3v8dvs/m3v8d2_{s}_B2{k}/labels"}
RUNS = {n: p for n, p in RUNS.items() if all(os.path.isdir(p.format(s=s, k=k)) for s in SCENES
                                              for k in ("", "_s1", "_s2"))}
SEEDS = ["", "_s1", "_s2"]
NO_IGNORE = "--no-ignore" in sys.argv
IGN = None if NO_IGNORE else IGNORE
TAG = "_noignore" if NO_IGNORE else ""
ZONED = [n for n in RUNS if n != "nozone"]
METRICS = (("AP", 0), ("found", 1), ("right", 2))


def scores():
    """(scene, run, rule) -> array (3 seeds, 3) of AP, found, right."""
    gts = load_dir(GT)
    out = {}
    for s in SCENES:
        gt = {k: b for k, b in gts.items() if k.startswith(s + "_frame_")}
        n_gt = sum(len(b) for b in gt.values())
        for name, path in RUNS.items():
            rows = {"circle": [], "iou": []}
            for k in SEEDS:
                pred = {x: b for x, b in load_dir(path.format(s=s, k=k)).items() if x in gt}
                res, per = evaluate(pred, gt, IGN)
                for rule in rows:
                    rows[rule].append((res["all"]["ap_" + rule], *found_right(per, rule, n_gt)))
            for rule in rows:
                out[(s, name, rule)] = np.array(rows[rule])
    return out


def main():
    r = scores()
    print("WITHOUT ignore regions" if NO_IGNORE else "with ignore regions")
    # AP, found, right per seed for the figure (notebooks/results_detection.ipynb)
    os.makedirs("results/fused_detector/zone_gain", exist_ok=True)
    with open(f"results/fused_detector/zone_gain/scores{TAG}.json", "w") as f:
        json.dump([{"scene": s, "run": n, "rule": rule, "ap": v[:, 0].tolist(), "found": v[:, 1].tolist(),
                    "right": v[:, 2].tolist()} for (s, n, rule), v in r.items()], f, indent=1)
    for rule in ("circle", "iou"):
        for metric, m in METRICS:
            print(f"\n{metric}, {rule} rule: mean +- sd over 3 seeds | gain over no zone, '*' = no overlap")
            print(f"{'scene':8s} " + " ".join(f"{n:>11s}" for n in RUNS) + " | "
                  + " ".join(f"{n:>9s}" for n in ZONED))
            passed = dict.fromkeys(ZONED, 0)
            for s in SCENES:
                v = {n: r[(s, n, rule)][:, m] for n in RUNS}
                cells = []
                for n in ZONED:
                    ok = v[n].min() > v["nozone"].max()
                    passed[n] += ok
                    cells.append(f"{v[n].mean() - v['nozone'].mean():+.2f}{'*' if ok else ' '}")
                print(f"{s:8s} " + " ".join(f"{v[n].mean():.2f}+-{v[n].std(ddof=1):.2f}".rjust(11) for n in RUNS)
                      + " | " + " ".join(c.rjust(9) for c in cells))
            print("scenes passing (>= 4 of 6 needed): " + ", ".join(f"{n} {passed[n]}/6" for n in ZONED))

    print("\nB2 against A, human zones, AP per seed (same input, only the training boxes differ)")
    for rule in ("circle", "iou"):
        for s in SCENES:
            a, b = r[(s, "A human", rule)][:, 0], r[(s, "B2 human", rule)][:, 0]
            rel = "B2 > A" if b.min() > a.max() else "A > B2" if a.min() > b.max() else "overlap"
            print(f"  {rule:6s} {s:8s} A {np.round(a, 2).tolist()}  B2 {np.round(b, 2).tolist()}  -> {rel}")
    print("\nfound = of 100 labelled insects, how many got a box; right = of 100 boxes, how many are on an insect; "
          "AP = one number over all cut-offs (no cut-off chosen).")


if __name__ == "__main__":
    main()
