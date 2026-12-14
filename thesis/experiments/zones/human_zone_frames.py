"""
Human-annotation zones from DVS frame f-1, f, or both: labels inside and zone area.

Run: python -m thesis.experiments.zones.human_zone_frames
"""

import json

import numpy as np

from thesis.data.dataset import RGB_W, RGB_H, load_rgb
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.zones.final_zones import SCENES, CORR, DISP_MARGIN, NEG_SHARE_MAX, Z_NEAR, scene_stats, sigma_from

VARIANTS = {"f-1": (-1,), "f": (0,), "f-1, f": (-1, 0)}
GRID = 8


def main():
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    gy, gx = np.mgrid[GRID // 2:RGB_H:GRID, GRID // 2:RGB_W:GRID]
    grid = raw_to_rect(rect, np.c_[gx.ravel(), gy.ravel()].astype(float))
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    corr = json.load(open(CORR))
    stats = {s: scene_stats(rect, human[s], rgb[s], np.array(corr[s]["coef_rect_px"])) for s in SCENES}

    print(f"{'scene':8s} | " + " | ".join(f"{v + ': inside %, area %':>24s}" for v in VARIANTS))
    means = {v: [] for v in VARIANTS}
    for scene in SCENES:
        others = [s for s in SCENES if s != scene]
        zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                      np.concatenate([stats[s][1] for s in others])), optics)
        if corr[scene]["negative_disparity_share"] > NEG_SHARE_MAX:
            p5, _, p95 = corr[scene]["disparity_p5_p50_p95"]
            zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
        else:
            zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
        coef = np.array(corr[scene]["coef_rect_px"])
        row = []
        for v, ks in VARIANTS.items():
            hit, area = [], []
            for f in sorted(f for f in rgb[scene] if rgb[scene][f]):
                recs = [r for k in ks for r in human[scene].get(f + k, [])]
                c = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in rgb[scene][f]])
                c = np.c_[np.clip(c[:, 0], 0, RGB_W - 1), np.clip(c[:, 1], 0, RGB_H - 1)]
                hit += list(zone.weights(raw_to_rect(rect, c), recs, coef, True) > 0.5)
                area.append(np.mean(zone.weights(grid, recs, coef, True) > 0.5))
            row.append((100 * np.mean(hit), 100 * np.mean(area)))
            means[v].append(row[-1])
        print(f"{scene:8s} | " + " | ".join(f"{a:16.1f} {b:7.2f}" for a, b in row), flush=True)
    print(f"{'mean':8s} | " + " | ".join(f"{np.mean([m[0] for m in means[v]]):16.1f} "
                                          f"{np.mean([m[1] for m in means[v]]):7.2f}" for v in VARIANTS))


if __name__ == "__main__":
    main()
