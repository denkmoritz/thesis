"""
Which motion map ("prev" or "median") puts its strongest motion on the insect inside its zone?

Output: results/experiments/motion/compare_motion_maps/results.json
Run: python -m thesis.experiments.motion.compare_motion_maps
"""

import glob
import json
import os

import cv2
import numpy as np

from thesis.data import scene6 as s6
from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H, load_rgb
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.motion.motion_maps import MIN_PIECE, read_frames, motion_maps, peaks
from thesis.zones.final_zones import SCENES, CORR, DISP_MARGIN, NEG_SHARE_MAX, Z_NEAR, scene_stats, sigma_from
from thesis.zones.detector_zones import K

OUT_DIR = "results/experiments/motion/compare_motion_maps"
MAPS = ("prev", "median")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    grid = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    corr = json.load(open(CORR))
    stats = {s: scene_stats(rect, human[s], rgb[s], np.array(corr[s]["coef_rect_px"])) for s in SCENES}
    masks6 = s6.load_masks("rgb")

    res = {}
    for scene in SCENES:
        others = [s for s in SCENES if s != scene]
        zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                      np.concatenate([stats[s][1] for s in others])), optics)
        if corr[scene]["negative_disparity_share"] > NEG_SHARE_MAX:  # sign check failed (scene 3), as zones/final_zones.py
            p5, _, p95 = corr[scene]["disparity_p5_p50_p95"]
            zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
        else:
            zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
        coef = np.array(corr[scene]["coef_rect_px"])
        cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rows, n_out, n_nozone = [], 0, 0
        for f in sorted(f for f in rgb[scene] if rgb[scene][f]):
            boxes = rgb[scene][f]
            recs = human[scene].get(f + K, [])
            if not recs:
                n_nozone += len(boxes)
                continue
            w = zone.weights(grid, recs, coef, True).reshape(RGB_H, RGB_W)
            n_pieces, lab = cv2.connectedComponents((w > 0.5).astype(np.uint8))
            maps = motion_maps(read_frames(cap, f, n_video))
            if scene == s6.SCENE:
                for mk in masks6.values():
                    if any(q in mk["frames"] for q in range(f - 10, f + 11)):
                        for m in maps.values():
                            m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
            for x, y, bw, bh in boxes:
                cx, cy = x + bw / 2, y + bh / 2
                pid = lab[int(np.clip(cy, 0, RGB_H - 1)), int(np.clip(cx, 0, RGB_W - 1))]
                piece = lab == pid
                if pid == 0 or piece.sum() < MIN_PIECE:
                    n_out += 1
                    continue
                hit = {}
                for k in MAPS:
                    if k not in maps:
                        hit[k] = False
                        continue
                    px, py = peaks(maps[k], piece, 1)[0]
                    hit[k] = bool(np.hypot(px - cx, py - cy) <= np.hypot(bw, bh) / 2)
                rows.append(dict(**hit))
        cap.release()
        res[scene] = dict(n=len(rows), n_outside=n_out, n_no_dvs=n_nozone,
                          all={k: float(np.mean([r[k] for r in rows])) for k in MAPS})
        print(f"{scene} done", flush=True)

    print("\nStrongest motion in the zone piece lies inside the label circle (% of labels in a zone piece)")
    print(f"{'scene':8s} {'labels':>6s} {'outside':>7s} {'no DVS':>6s} | {'prev':>5s} {'median':>6s}")
    for s, r in res.items():
        print(f"{s:8s} {r['n']:6d} {r['n_outside']:7d} {r['n_no_dvs']:6d} | {100 * r['all']['prev']:5.0f} "
              f"{100 * r['all']['median']:6.0f}")
    print("\nlabels = RGB labels whose centre lies in a zone piece (weight > 0.5, >= 50 px); outside = labels outside every "
          "piece; no DVS = labels in frames without a certain human DVS box at f-1 (not counted).")
    json.dump(res, open(f"{OUT_DIR}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
