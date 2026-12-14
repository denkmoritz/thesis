"""
Calibrate DVS <-> RGB from one per-day recording and compare with the label-free correction.

Chooses the frame shift k (E2V i+k / RGB i) by lowest RMS, calibrates ('full' and 'pose only'),
and prints the row offset of the day's scenes for old, old + label-free and new calibration.

Run: python -m thesis.experiments.calibration_per_day.calibrate_day 2022-10-04_16-18-06
"""

import json
import sys

import cv2
import numpy as np

from thesis.calibration import stereo_calibration as cb
from thesis.data.dataset import load_rgb
from thesis.calibration import check_calibration as s2
from thesis.zones import rectification as s3
from thesis.experiments.calibration_per_day import day_recordings as s9
from thesis.experiments.calibration_per_day import board_detection as s9d

SCENES = {"2022-10-04": ["6_h-h-h"], "2022-10-27": ["1_l-l-l", "2_l-h-l"],
          "2022-10-28": ["3_m-h-h", "4_m-m-h", "5_h-l-h"]}
SHIFTS = (-3, -2, -1, 0, 1)


def e2v_grid(rec, j, cache={}):
    """Board in E2V frame j (None if not found or no such frame)."""
    if (rec, j) not in cache:
        img = cv2.imread(f"{s9d.OUT_DIR}/{rec}/dvs_e2v/{j:05d}.png", cv2.IMREAD_GRAYSCALE)
        cache[rec, j] = None if img is None else s9d.find_grid(img, "dvs")
    return cache[rec, j]


def fit(rec, dr, k, old):
    frames = [i for i in sorted(dr) if e2v_grid(rec, i + k) is not None]
    obj = [cb.OBJECT_POINTS.copy() for _ in frames]
    pl = [np.float32(e2v_grid(rec, i + k)).reshape(-1, 1, 2) for i in frames]
    pr = [np.float32(dr[i]).reshape(-1, 1, 2) for i in frames]
    return s9.calibrate(obj, pl, pr, old), pl, pr


def main(rec):
    dr = s9d.detect(rec, "rgb")
    old = dict(np.load(s2.CALIB))
    print(f"{rec}: board in RGB {len(dr)} frames (every {s9d.STRIDE}th); E2V searched at i+k")
    print(f"\nTiming: calibration fitted on E2V i+k vs RGB i")
    fits = {}
    for k in SHIFTS:
        fits[k] = fit(rec, dr, k, old)
        c = fits[k][0]
        print(f"  k={k:+d}: {len(fits[k][1]):3d} pairs   pose only RMS {c['pose only']['rms']:5.2f} epipolar "
              f"{c['pose only']['epi']:5.2f}   full RMS {c['full']['rms']:5.2f} epipolar {c['full']['epi']:5.2f}")
    k = min(fits, key=lambda k: fits[k][0]["pose only"]["rms"])
    cals, pl, pr = fits[k]
    print(f"  -> k = {k:+d} used")
    rot = lambda R: np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
    print(f"\nCalibration with k = {k:+d}\n  {'variant':9s} {'kept':>4s} {'RMS px':>6s} {'epipolar px':>11s} {'focal DVS':>9s} {'focal RGB':>9s} "
          f"{'rotation deg':>12s} {'baseline direction':>22s} {'cover DVS':>9s} {'cover RGB':>9s}")
    for name, c in [("old 24 Oct", dict(old, n=0, rms=np.nan, epi=np.nan))] + list(cals.items()):
        print(f"  {name:9s} {c['n']:4d} {c['rms']:6.2f} {c['epi']:11.2f} {c['KL'][0, 0]:9.0f} {c['KR'][0, 0]:9.0f} "
              f"{rot(c['R']):12.2f} {str(np.round(c['T'].ravel() / np.linalg.norm(c['T']), 3)):>22s} "
              f"{s9.coverage(pl, s9.SIZE_L):9.0%} {s9.coverage(pr, s9.SIZE_R):9.0%}")
    print("  (epipolar px = mean symmetric epipolar error of the kept pairs, as in calibration/stereo_calibration.py)")

    lf = json.load(open(s9.LABELFREE))
    old_rect = s9.make_rect(old)
    for scene in SCENES[rec[:10]]:
        dvs = s3.load_dvs(scene)
        rgb = load_rgb(scene)
        print(f"\n{scene}: row offset DVS line vs my RGB labels (RGB px), all labelled frames, nothing fitted\n"
              f"  {'calibration':32s} {'n':>4s} {'median |.|':>9s} {'< 5 px':>7s} {'< 10 px':>8s} {'signed':>9s} "
              f"{'disp <= 0':>9s} {'depth m':>9s}")
        print(s9.scene_row("old (24 Oct)", old_rect, dvs, rgb))
        print(s9.scene_row("old + label-free correction", old_rect, dvs, rgb, np.array(lf[scene]["coef_rect_px"])))
        for name, c in cals.items():
            print(s9.scene_row(f"{rec[5:]} {name}", s9.make_rect(c), dvs, rgb))
    print("\nmedian |.| = median distance label - line; signed = median with sign; disp <= 0 = share of impossible"
          "\n(negative) disparities; depth = median insect depth from the positive disparities")


if __name__ == "__main__":
    main(sys.argv[1])
