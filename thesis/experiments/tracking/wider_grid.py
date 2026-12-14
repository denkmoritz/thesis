"""
Is the tracker settings grid of tracking/choose_settings.py wide enough? Runs a wider grid (first seed).

Output: results/experiments/tracking/wider_grid/search.json
Run: python -m thesis.experiments.tracking.wider_grid
"""

import itertools
import json
import os
from multiprocessing import Pool

import numpy as np

from thesis.tracking import tracker as s19
from thesis.tracking import choose_settings as s20
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import detections

OUT_DIR = "results/experiments/tracking/wider_grid"
GRID = dict(CONTINUE=[0.125, 0.25, 0.5, 1.0], MIN_HITS=[2, 3, 5, 8, 12], MAX_GAP=[0.05, 0.1, 0.2, 0.4],
            DRIFT=[5.0, 10.0, 20.0, 40.0])

TIMES, CUTS = np.load(s19.TIMES), json.load(open(s19.CUTS))
DET = {s: detections(s) for s in SCENES}
ANN = {s: s20.annotations(s) for s in SCENES}
ERR = {s: s19.centre_error(s, DET[s][0], CUTS[s]["confidence_cutoff"]) for s in SCENES}
NOISE = {s: s19.robust_std(np.concatenate([ERR[o] for o in SCENES if o != s])) for s in SCENES}


def f1_row(c):
    row = []
    for s in SCENES:
        tr = s20.run(DET[s][0], TIMES[s], CUTS[s]["confidence_cutoff"], NOISE[s], c)
        row.append(s20.score(ANN[s], tr[:, :6], DET[s][1])[0])
    return row


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f"{len(combos)} combinations x {len(SCENES)} scenes", flush=True)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        f1 = np.array(pool.map(f1_row, combos, chunksize=4))
    json.dump(dict(scenes=SCENES, combos=combos, f1=f1.round(2).tolist()), open(f"{OUT_DIR}/search.json", "w"),
              indent=1)

    old = json.load(open("results/tracking/choose_settings/search.json"))
    key = lambda c: (c["CONTINUE"], c["MIN_HITS"], c["MAX_GAP"], c["DRIFT"])
    idx = {key(c): i for i, c in enumerate(combos)}
    diff = max(abs(f1[idx[key(c)]] - np.array(row)).max() for c, row in zip(old["combos"], old["f1"]))
    print(f"check: old-grid F1 reproduced, largest difference {diff:.2f} points")
    in_old = np.array([all(c[k] in s20.GRID[k] for k in GRID) for c in combos])

    print("\nper left-out scene: chosen on the other five (mean F1 there) -> F1 on the left-out scene")
    print(f"{'scene':8s} | {'old grid':44s} | {'wide grid':44s} | gain other five / left-out")
    gains, gains_out = [], []
    for j, s in enumerate(SCENES):
        others = np.delete(f1, j, axis=1).mean(1)
        res = []
        for mask in (in_old, np.ones(len(combos), bool)):
            i = int(np.where(mask, others, -np.inf).argmax())
            c = combos[i]
            res.append((others[i], f1[i, j], f"cont {c['CONTINUE']:g}, min {c['MIN_HITS']}, gap {c['MAX_GAP']:g}, "
                                              f"drift {c['DRIFT']:g}"))
        gains.append(res[1][0] - res[0][0])
        gains_out.append(res[1][1] - res[0][1])
        print(f"{s:8s} | {res[0][2]:30s} {res[0][0]:5.1f} {res[0][1]:5.1f} | {res[1][2]:30s} {res[1][0]:5.1f} "
              f"{res[1][1]:5.1f} | {gains[-1]:+5.2f} / {gains_out[-1]:+5.2f}")
    print(f"\nmean gain: other five {np.mean(gains):+.2f}, left-out {np.mean(gains_out):+.2f} F1 points; "
          f"largest on the left-out scene {max(gains_out, key=abs):+.2f}")

    print("\nbest mean F1 over all six scenes per value (other settings free), wide grid:")
    for k, vals in GRID.items():
        best = [f1[[i for i, c in enumerate(combos) if c[k] == v]].mean(1).max() for v in vals]
        print(f"  {k:8s} " + "  ".join(f"{v:g}: {b:5.1f}" for v, b in zip(vals, best)))


if __name__ == "__main__":
    main()
