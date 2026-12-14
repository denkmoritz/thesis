"""
How many RGB labels lie outside the DVS field of view (inside, outside, or depending on depth)?

Output: results/experiments/data_checks/labels_outside_dvs_view/<scene>_fov.jpg
Run: python -m thesis.experiments.data_checks.labels_outside_dvs_view
"""

import json
import os

import cv2
import numpy as np

from thesis.data.dataset import RGB_W, RGB_H, read_frame
from thesis.zones.zone import raw_to_rect
from thesis.zones.final_zones import SCENES
from thesis.tracking.tracker import CUTS
from thesis.tracking.rgb_reference_ids import OUT_DIR as IDS26A, zones

OUT_DIR = "results/experiments/data_checks/labels_outside_dvs_view"
N_D = 41
STEP = 8  # px grid for the outline image


def dvs_in_view(rect, xr, yr):
    """Rectified DVS points -> True where they map into the (scaled) DVS image."""
    mx, my = rect["mapL"]
    xi, yi = np.round(xr).astype(int), np.round(yr).astype(int)
    ok = (xi >= 0) & (xi < RGB_W) & (yi >= 0) & (yi < RGB_H)
    sx, sy = np.full(xr.shape, -1.0), np.full(xr.shape, -1.0)
    sx[ok], sy[ok] = mx[yi[ok], xi[ok]], my[yi[ok], xi[ok]]
    return ok & (sx >= 0) & (sx <= RGB_W - 1) & (sy >= 0) & (sy <= RGB_H - 1)


def in_view(rect, zone, coef, raw):
    """(n, N_D) bool: RGB raw points in the DVS view for each disparity of the zone range."""
    a, b, c = coef
    p = raw_to_rect(rect, raw)
    x, y = p[:, :1], p[:, 1:]
    d = np.linspace(zone.d_lo, zone.d_hi, N_D)[None]
    return dvs_in_view(rect, x + d, np.broadcast_to(y * (1 - c) - a - b * x, (len(p), N_D)))


def picture(scene, rect, zone, coef, labels, outside):
    f = int(labels[np.argmax(outside), 0]) if outside.any() else int(labels[0, 0])
    img = read_frame(scene, "rgb", f)
    sy, sx = np.mgrid[0:RGB_H:STEP, 0:RGB_W:STEP]
    v = in_view(rect, zone, coef, np.c_[sx.ravel(), sy.ravel()].astype(float))
    for k, col in ((0, (0, 255, 255)), (N_D - 1, (255, 255, 0))):
        m = cv2.resize(v[:, k].reshape(sx.shape).astype(np.uint8), (RGB_W, RGB_H), interpolation=cv2.INTER_NEAREST)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnt, -1, col, 3)
    for r, out in zip(labels, outside):
        x1, y1, x2, y2 = r[1:5].astype(int)
        cv2.rectangle(img, (x1 - 12, y1 - 12), (x2 + 12, y2 + 12), (0, 0, 255) if out else (0, 255, 0), 2)
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.putText(img, f"{scene} RGB frame {f}: DVS view at d = {zone.d_lo:.0f} (yellow) and {zone.d_hi:.0f} rect px "
                     f"(cyan); all labels of the scene, red = outside", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f"{OUT_DIR}/{scene}_fov.jpg", cv2.resize(img, (1280, 800)))


def main():
    zs, rect, _ = zones(json.load(open(CUTS)))
    print("RGB labels (tracking/rgb_reference_ids.py, label centre) against the DVS field of view over the zone depth range\n")
    head = (f"{'scene':8s} | {'labels':>6s} {'inside':>6s} {'depends':>7s} {'outside':>7s} {'out %':>6s} | "
            f"{'no ID':>5s} {'of them outside':>15s} {'+ depends':>9s}")
    print(head)
    print("-" * len(head))
    tot = np.zeros(6, int)
    for scene in SCENES:
        zone, coef = zs[scene]
        labels = np.load(f"{IDS26A}/rgb_ids/{scene}.npz")["ids"]
        cx, cy = (labels[:, 1] + labels[:, 3]) / 2, (labels[:, 2] + labels[:, 4]) / 2
        v = in_view(rect, zone, coef, np.c_[cx, cy])
        inside, outside = v.all(1), ~v.any(1)
        depends = ~inside & ~outside
        no_id = labels[:, 6] == 2
        row = [len(labels), inside.sum(), depends.sum(), outside.sum(), no_id.sum(), (no_id & outside).sum()]
        tot += row
        print(f"{scene:8s} | {row[0]:6d} {row[1]:6d} {row[2]:7d} {row[3]:7d} {100 * row[3] / row[0]:6.1f} | "
              f"{row[4]:5d} {row[5]:15d} {(no_id & depends).sum():9d}"
              f"   (d {zone.d_lo:+.0f}..{zone.d_hi:+.0f})")
        picture(scene, rect, zone, coef, labels, outside)
    print("-" * len(head))
    print(f"{'all':8s} | {tot[0]:6d} {tot[1]:6d} {tot[2]:7d} {tot[3]:7d} {100 * tot[3] / tot[0]:6.1f} | "
          f"{tot[4]:5d} {tot[5]:15d}")


if __name__ == "__main__":
    main()
