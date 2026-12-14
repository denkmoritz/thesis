"""
Tracking results over the three seeds (common/seeds.py) and the seed rule.

Prints mean and range (worst - best seed) of IDF1, HOTA, recall and precision per scene and
tracker, and whether IDF1 differences pass the seed rule.

Output: results/tracking/over_seeds/summary.json
Run: python -m thesis.tracking.over_seeds
"""

import json
import os

import numpy as np

from thesis.common import seeds as sd
from thesis.zones.final_zones import SCENES
from thesis.tracking.dense_scores import CLIPS

OUT_DIR = "results/tracking/over_seeds"
MEASURES = {"IDF1": "idf1", "HOTA": "HOTA", "found": "recall", "right": "precision"}
RGB_NAMES = ("rgb", "fused", "carried", "dvs")
PAIRS = [("carried", "rgb"), ("carried", "fused"), ("fused", "rgb"), ("dvs", "carried"), ("dvs", "rgb")]


def load(step, seed):
    p = f"{sd.out(f'results/{step}', seed)}/scores.json"
    return json.load(open(p)) if os.path.exists(p) else None


def table(get, rows, names, title):
    """get(row, name, seed) -> score dict. Returns {row: {name: {measure: [3 values]}}}."""
    res = {r: {n: {m: [100 * float(get(r, n, k)[key]) for k in sd.SEEDS] for m, key in MEASURES.items()}
               for n in names} for r in rows}
    print(f"\n{title}\nmean over seeds 0/1/2 [worst-best range]")
    print(f"{'':18s} {'tracker':8s} | " + " | ".join(f"{m:>13s}" for m in MEASURES))
    for r in rows + ["mean"]:
        for n in names:
            if r == "mean":
                v = {m: list(np.mean([res[x][n][m] for x in rows], axis=0)) for m in MEASURES}
            else:
                v = res[r][n]
            print(f"{r:18s} {n:8s} | " + " | ".join(f"{np.nanmean(v[m]):5.1f} [{np.ptp(v[m]):4.1f}]".rjust(13)
                                                   for m in MEASURES))
        print()
    return res


def seed_rule(res, rows, title, pairs=PAIRS):
    print(f"{title}: IDF1, A vs B. 'A' / 'B' = that one better by the rule, '-' = no difference by the rule")
    print(f"{'':18s} | " + " | ".join(f"{a + ' vs ' + b:>19s}" for a, b in pairs))
    out = {}
    for r in rows + ["mean"]:
        cells = []
        for a, b in pairs:
            if r == "mean":
                va, vb = (list(np.mean([res[x][n]["IDF1"] for x in rows], axis=0)) for n in (a, b))
            else:
                va, vb = res[r][a]["IDF1"], res[r][b]["IDF1"]
            d = np.mean(va) - np.mean(vb)
            big = abs(d) > max(np.ptp(va), np.ptp(vb))
            strict = "A" if min(va) > max(vb) else "B" if min(vb) > max(va) else "-"
            loose = ("A" if d > 0 else "B") if big else "-"
            out[f"{r}/{a}-{b}"] = dict(diff=d, diff_gt_range=loose, min_gt_max=strict)
            cells.append(f"{d:+6.1f} {loose:>4s} {strict:>4s}")
        print(f"{r:18s} | " + " | ".join(f"{c:>19s}" for c in cells))
    print(f"   (each cell: mean A - mean B in IDF1 points, then diff > range, then min > max)\n")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    s25 = {k: load("tracking/joining", k) for k in sd.SEEDS}
    s26 = {k: load("tracking/rgb_tracking", k) for k in sd.SEEDS}
    s27 = {k: load("tracking/dense_scores", k) for k in sd.SEEDS}
    for name, d in (("tracking/joining", s25), ("tracking/rgb_tracking", s26), ("tracking/dense_scores", s27)):
        missing = [k for k, v in d.items() if v is None]
        print(f"{name}: seeds {[k for k in sd.SEEDS if k not in missing]} found" + (f", MISSING {missing}" if missing else ""))
    summary = {}

    if all(s25.values()):
        for v in ("a", "b"):
            res = table(lambda r, n, k: s25[k][f"{r}/{v}/all"]["after"], list(SCENES), ["dvs"],
                        f"DVS tracker (tracking/joining.py, stitched) on ALL DVS frames, tracking/reference_ids.py reference, cut-off ({v})")
            summary[f"dvs_all_frames/{v}"] = res

    if all(s26.values()):
        for v in ("a", "b"):
            res = table(lambda r, n, k: s26[k][f"{r}/{v}/{n}"], list(SCENES), RGB_NAMES,
                        f"SPARSE labelled RGB frames (tracking/rgb_tracking.py), cut-off ({v}); dvs = DVS tracks in DVS on the same frames")
            summary[f"sparse/{v}"] = dict(scores=res, rule=seed_rule(res, list(SCENES), f"Seed rule, sparse, ({v})"))

    if all(s27.values()):
        res = table(lambda r, n, k: s27[k]["scores"][f"{r}/main/{n}"], list(CLIPS), RGB_NAMES,
                    "DENSE clips (tracking/dense_scores.py, main version), cut-off (a)")
        summary["dense/a"] = dict(scores=res, rule=seed_rule(res, list(CLIPS), "Seed rule, dense, (a)"))

    json.dump(summary, open(f"{OUT_DIR}/summary.json", "w"), indent=1, default=float)
    print("IDF1 = of 100 boxes, how many are on the right insect under its one track; HOTA = finding and keeping "
          "the ID in one number; found = of 100 reference boxes, how many got a track box; right = of 100 track "
          "boxes, how many are on a reference box. [x] = worst-best range over the three seeds.")
    print("Seed k = DVS network k + RGB networks k (fused zones from DVS seed 0), every setting chosen per seed on "
          "the other five scenes.")


if __name__ == "__main__":
    main()
