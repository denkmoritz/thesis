"""
YOLOv7, YOLOv8 and YOLO11 as DVS detector: best F1, and precision / recall at the F2 cut-off
chosen on the other five scenes, mean +- sd over the seeds.

Run: python -m thesis.experiments.dvs_detector.yolo_versions
"""

import json
import os

import numpy as np

from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import detector_curve, best_f2

ULTRA = "results/runs/dvs_ultra/frames"
# model -> {seed: npz path pattern ({s} = scene)}
MODELS = {"YOLOv7": {0: "results/runs/dvs/frames/{s}.npz", 1: ULTRA + "/dvs_yolov7_{s}_s1.npz",
                     2: ULTRA + "/dvs_yolov7_{s}_s2.npz"},
          "YOLOv8l": {k: ULTRA + f"/dvs_yolov8l_{{s}}_s{k}.npz" for k in (0, 1, 2)},
          "YOLO11l": {k: ULTRA + f"/dvs_yolo11l_{{s}}_s{k}.npz" for k in (0, 1, 2)}}


def scores(path):
    """scene -> (F1 best, P, R at the F2 cut-off of the other scenes, cut-off), or None if a scene is missing."""
    if not all(os.path.exists(path.format(s=s)) for s in SCENES):
        return None
    curves = {}
    for s in SCENES:
        d = np.load(path.format(s=s))
        curves[s] = detector_curve(s, d["det"], int(d["n_video"]))
    out = {}
    for s in SCENES:
        conf, hit, n_gt = curves[s]
        o = np.argsort(-conf)
        tp = np.cumsum(hit[o])
        f1 = (2 * tp / (np.arange(1, len(tp) + 1) + n_gt)).max()
        thr = best_f2([curves[x] for x in SCENES if x != s])[0]
        sel = conf >= thr
        out[s] = (f1, hit[sel].sum() / max(sel.sum(), 1), hit[sel].sum() / n_gt, thr)
    return out


def main():
    res = {}
    for name, seeds in MODELS.items():
        runs = [scores(path) for path in seeds.values()]
        runs = [r for r in runs if r]
        if runs:
            res[name] = runs
        print(f"{name}: {len(runs)} of {len(seeds)} seeds complete", flush=True)
    for title, i in (("F1 best (threshold chosen on the scene)", 0), ("precision at the F2 cut-off", 1),
                     ("recall at the F2 cut-off", 2)):
        print(f"\n{title}, %: mean +- sd over seeds")
        print(f"{'model':8s} " + " ".join(f"{s:>12s}" for s in SCENES) + f" {'mean':>12s}")
        for name, runs in res.items():
            v = np.array([[r[s][i] for s in SCENES] for r in runs]) * 100
            v = np.c_[v, v.mean(1)]
            sd = v.std(0, ddof=1) if len(v) > 1 else np.zeros(v.shape[1])
            print(f"{name:8s} " + " ".join(f"{m:6.1f}+-{e:4.1f}" for m, e in zip(v.mean(0), sd)))
    os.makedirs("results/experiments/dvs_detector/yolo_versions", exist_ok=True)
    with open("results/experiments/dvs_detector/yolo_versions/results.json", "w") as f:
        json.dump([{"model": name, "seed": k, "scene": sc, "f1_best": float(v[0]), "p_f2": float(v[1]),
                    "r_f2": float(v[2]), "cut_f2": float(v[3])}
                   for name, runs in res.items() for k, r in enumerate(runs) for sc, v in r.items()], f, indent=1)
    print("\nsd 0 = one seed only. experiments/dvs_detector/degradation.py: zone AP follows recall, mostly in scenes 3 and 4.")


if __name__ == "__main__":
    main()
