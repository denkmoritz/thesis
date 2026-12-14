"""
Score the runs with human DVS zones next to the semi-automatic chain (detector zones), scene by scene.

Run: python -m thesis.fused_detector.score_zone_sources
"""

import os

import numpy as np

from thesis.common.scoring import load_dir, evaluate
from thesis.zones.final_zones import SCENES
from thesis.config import WORK

GT = f"{WORK}/dataset_m3d/A/labels/all"
IGNORE = "results/zones/final_zones/ignore"
COLS = [("A human", "results/runs/m3/m3_{s}_A/labels"), ("B2 human", "results/runs/m3/m3_{s}_B2/labels"),
        ("A auto", "results/runs/m3d/m3d_{s}_A/labels"), ("B2 auto", "results/runs/m3d/m3d_{s}_B2/labels"),
        ("free auto", "results/zones/detector_zones/zone_motion/labels")]


def found_right(per, rule, n_gt):
    conf = np.concatenate([per[k][rule]["pred"][:, 4] for k in per])
    tp = np.concatenate([per[k][rule]["tp"] for k in per]).astype(bool)
    if not len(conf):
        return 0.0, 0.0
    o = np.argsort(-conf)
    t = np.cumsum(tp[o])
    n = np.arange(1, len(t) + 1)
    i = int((2 * t / (n + n_gt)).argmax())
    return t[i] / n_gt, t[i] / n[i]


def main():
    gts = load_dir(GT)
    for rule, title in (("circle", "position only (circle rule)"), ("iou", "position and size (IoU >= 0.5)")):
        print(f"\n{title}: found / right at the best cut-off, AP in brackets; ignore regions used")
        print(f"{'scene':8s} " + " ".join(f"{n:>18s}" for n, _ in COLS))
        for s in SCENES:
            gt = {k: b for k, b in gts.items() if k.startswith(s + "_frame_")}
            n_gt = sum(len(b) for b in gt.values())
            cells = []
            for _, path in COLS:
                path = path.format(s=s)
                if not os.path.isdir(path):
                    cells.append(f"{'n/a':>18s}")
                    continue
                res, per = evaluate({k: b for k, b in load_dir(path).items() if k in gt}, gt, IGNORE)
                fd, rt = found_right(per, rule, n_gt)
                cells.append(f"{fd:4.0%} / {rt:4.0%} ({res['all']['ap_' + rule]:.2f})")
            print(f"{s:8s} " + " ".join(f"{c:>18s}" for c in cells))


if __name__ == "__main__":
    main()
