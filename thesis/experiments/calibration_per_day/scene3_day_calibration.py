"""
Detector without training on scene 3 with two zones: A old calibration + label-free correction
(zones/final_zones.py), B the 28 Oct day calibration without correction.

Output: results/experiments/calibration_per_day/scene3_day_calibration/<A|B>/
Run: python -m thesis.experiments.calibration_per_day.scene3_day_calibration
"""

import json
import os

import cv2
import numpy as np

from thesis.data.dataset import DATA_DIR, SCENES, RGB_W, RGB_H, load_rgb, center
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.common.scoring import load_dir, evaluate
from thesis.motion.motion_maps import read_frames, motion_maps, peaks
from thesis.motion.reference_without_training import refine, dedupe, N_ZONE_PEAKS
from thesis.calibration import check_calibration as s2
from thesis.experiments.calibration_per_day import day_recordings as s9
from thesis.experiments.calibration_per_day import board_detection as s9d
from thesis.experiments.calibration_per_day import calibrate_day as s9e
from thesis.zones import final_zones as s14

OUT_DIR = "results/experiments/calibration_per_day/scene3_day_calibration"
REC = "2022-10-28_15-26-49"
SCENE = "3_m-h-h"
CAL_FILE = f"{s9d.OUT_DIR}/{REC}/calibration_full.npz"
K_PAIR = -1  # E2V i-1 <-> RGB i (experiments/calibration_per_day/calibrate_day.py)


def day_calibration():
    if not os.path.exists(CAL_FILE):
        old = dict(np.load(s2.CALIB))
        cals, pl, _ = s9e.fit(REC, s9d.detect(REC, "rgb"), K_PAIR, old)
        cal = cals["full"]
        np.savez(CAL_FILE, **{k: np.asarray(v) for k, v in cal.items()})
        print(f"day calibration fitted on {len(pl)} pairs, {cal['n']} kept, RMS {cal['rms']:.2f}; saved {CAL_FILE}")
    return dict(np.load(CAL_FILE))


def main():
    corr = json.load(open(s14.CORR))
    old_rect = setup()
    day_rect = s9.make_rect(day_calibration())
    optics = old_rect["KR"][1, 1] / np.load(s2.CALIB)["KL"][1, 1]

    # sigma and size ratio from the other five scenes, exactly as zones/final_zones.py
    data = {s: (load_dvs(s), load_rgb(s)) for s in SCENES}
    stats = {s: s14.scene_stats(old_rect, *data[s], np.array(corr[s]["coef_rect_px"])) for s in SCENES}
    others = [s for s in SCENES if s != SCENE]
    rows, vals = s14.sigma_from(np.concatenate([stats[s][0] for s in others]),
                                np.concatenate([stats[s][1] for s in others]))
    ratio = float(np.median(np.concatenate([stats[s][2] for s in others])))

    za = Zone(old_rect, rows, vals, optics)
    p5, _, p95 = corr[SCENE]["disparity_p5_p50_p95"]
    za.d_lo, za.d_hi = p5 - s14.DISP_MARGIN, p95 + s14.DISP_MARGIN
    zb = Zone(day_rect, rows, vals, optics)
    zb.d_lo, zb.d_hi = 0.0, day_rect["fB_mm"] / s14.Z_NEAR
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    raw = np.c_[fx.ravel(), fy.ravel()]
    variants = {"A": (za, raw_to_rect(old_rect, raw), np.array(corr[SCENE]["coef_rect_px"])),
                "B": (zb, raw_to_rect(day_rect, raw), np.zeros(3))}
    print(f"{SCENE}: box = DVS box x {ratio:.2f}; A along the line: disparity {za.d_lo:+.0f}..{za.d_hi:+.0f} rect px; "
          f"B: 0.2 m .. infinity (disparity 0..{zb.d_hi:.0f} rect px)", flush=True)
    for v in variants:
        for sub in ("labels", "ignore"):
            os.makedirs(f"{OUT_DIR}/{v}/{sub}", exist_ok=True)

    dvs, rgb = data[SCENE]
    cap = cv2.VideoCapture(f"{DATA_DIR}/{SCENE}_rgb.mp4")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gts, info = {}, {v: ([], [], 0) for v in variants}
    for f in sorted(f for f in rgb if rgb[f]):
        stem = f"{SCENE}_frame_{f:06d}"
        boxes = rgb[f]
        gts[stem] = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3], 1.0] for b in boxes])
        m = motion_maps(read_frames(cap, f, n_video))["median"]
        recs = dvs.get(f + s14.K, [])
        cx = np.clip(np.array([center(b)[0] for b in boxes]).astype(int), 0, RGB_W - 1)
        cy = np.clip(np.array([center(b)[1] for b in boxes]).astype(int), 0, RGB_H - 1)
        for v, (zone, grid, coef) in variants.items():
            covered, union, preds = np.zeros(len(boxes), bool), np.zeros((RGB_H, RGB_W), bool), []
            ignore = np.zeros((RGB_H, RGB_W), np.uint8)
            n_ign = 0
            for r in recs:
                piece = zone.weights(grid, [r], coef, True).reshape(RGB_H, RGB_W) > 0.5
                hit = piece[cy, cx]
                covered |= hit
                union |= piece
                if not hit.any():
                    ignore[piece] = 255
                    n_ign += 1
                w, h = r["box"][2] * ratio, r["box"][3] * ratio
                for x, y in peaks(m, piece, N_ZONE_PEAKS):
                    if m[y, x] > 0:
                        preds.append((*refine(m, x, y, max(w, h, 8)), w, h, m[y, x] / 255))
            in_zone, areas, ign = info[v]
            info[v] = (in_zone + list(covered), areas + [union.mean()], ign + n_ign)
            with open(f"{OUT_DIR}/{v}/labels/{stem}.txt", "w") as fh:
                for px, py, w, h, conf in dedupe(preds):
                    fh.write(f"0 {px / RGB_W:.6f} {py / RGB_H:.6f} {w / RGB_W:.6f} {h / RGB_H:.6f} {conf:.6f}\n")
            cv2.imwrite(f"{OUT_DIR}/{v}/ignore/{stem}.png", cv2.resize(ignore, (RGB_W // 4, RGB_H // 4),
                                                                      interpolation=cv2.INTER_NEAREST))
    cap.release()

    print(f"\n{SCENE}, {len(gts)} labelled frames, {sum(len(g) for g in gts.values())} labels")
    print(f"  {'zone':42s} {'label in zone':>13s} {'zone area':>9s} {'no label':>8s} | {'AP circle':>9s} "
          f"{'with ignore':>11s} {'AP IoU':>7s} {'with ignore':>11s} {'best F1':>7s} {'with ignore':>11s}")
    names = {"A": "A old calibration + label-free (zones/final_zones.py)", "B": "B day calibration 28 Oct, no correction"}
    for v in variants:
        pr = load_dir(f"{OUT_DIR}/{v}/labels")
        a = evaluate(pr, gts)[0]["all"]
        b = evaluate(pr, gts, ignore_dir=f"{OUT_DIR}/{v}/ignore")[0]["all"]
        in_zone, areas, ign = info[v]
        print(f"  {names[v]:42s} {np.mean(in_zone):13.0%} {np.mean(areas):9.2%} {ign:8d} | {a['ap_circle']:9.3f} "
              f"{b['ap_circle']:11.3f} {a['ap_iou']:7.3f} {b['ap_iou']:11.3f} {a['f1_best']:7.2f} {b['f1_best']:11.2f}")
    print("label in zone = RGB label centres with zone weight > 0.5; zone area = mean share of the image with weight > 0.5;")
    print("no label = DVS insects whose zone holds no RGB label (ignore regions); zones/final_zones.py scene 3 for reference:")
    print("AP circle 0.72 (0.80 with ignore), AP IoU 0.28")


if __name__ == "__main__":
    main()
