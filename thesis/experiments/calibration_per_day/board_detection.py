"""
Find the circle board in the E2V and RGB frames of a per-day calibration recording.

Dark blobs are kept only if the ring around them is bright and even (dots on the white board);
findCirclesGrid (asymmetric 4x11) then runs on the kept dots. Every STRIDE-th frame.

Output: results/experiments/calibration_per_day/frames/<rec>/det_<cam>.npz
Run: python -m thesis.experiments.calibration_per_day.board_detection 2022-10-04_16-18-06
"""

import glob
import os
import sys
import time

import cv2
import numpy as np

from thesis.calibration import stereo_calibration as cb
from thesis.config import DAY_CALIBRATION

SRC = DAY_CALIBRATION
OUT_DIR = "results/experiments/calibration_per_day/frames"
STRIDE = 5
CONTRAST = {"dvs": 30, "rgb": 40}  # grey levels ring - core


def board_dots(grey, contrast):
    """(n, 3) x, y, radius of the dark blobs with a bright, even ring around them."""
    keep, (h, w) = [], grey.shape
    for k in cb.BLOB_DETECTOR.detect(grey):
        x, y, r = k.pt[0], k.pt[1], k.size / 2
        R = int(np.ceil(2.6 * r))
        x0, x1, y0, y1 = int(x) - R, int(x) + R + 1, int(y) - R, int(y) + R + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            continue
        patch = grey[y0:y1, x0:x1].astype(float)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(xx - x, yy - y)
        ring, core = patch[(dist > 1.6 * r) & (dist < 2.5 * r)], patch[dist < 0.6 * r]
        if len(ring) < 8 or not len(core):
            continue
        c = ring.mean() - core.mean()
        if c > contrast and ring.std() < 0.25 * c:
            keep.append((x, y, r))
    return np.float32(keep).reshape(-1, 3)


def find_grid(img, cam):
    """(44, 2) circle centres in calibration/stereo_calibration.py order, or None."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    dots = board_dots(grey, CONTRAST[cam])
    if len(dots) < 44:
        return None
    clean = np.full_like(grey, 255)
    for x, y, r in dots:
        cv2.circle(clean, (int(round(x)), int(round(y))), max(int(round(r)), 2), 0, -1)
    found, c = cb.detect_grid(clean)
    if not found:
        return None
    d = np.linalg.norm(c.reshape(-1, 1, 2) - dots[None, :, :2], axis=2)
    j = d.argmin(1)
    if len(set(j.tolist())) < 44 or d.min(1).max() > 2:
        return None
    return dots[j, :2]


def frames(rec, cam):
    """(index, image) for every STRIDE-th frame."""
    if cam == "dvs":
        for path in sorted(glob.glob(f"{OUT_DIR}/{rec}/dvs_e2v/*.png")):
            i = int(os.path.basename(path)[:-4])
            if i % STRIDE == 0:
                yield i, cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return
    cap, i = cv2.VideoCapture(f"{SRC}/{rec}_rgb.mp4"), 0
    while True:
        if i % STRIDE:
            if not cap.grab():
                return
        else:
            ok, img = cap.read()
            if not ok:
                return
            yield i, img
        i += 1


def detect(rec, cam, refresh=False):
    cache = f"{OUT_DIR}/{rec}/det_{cam}.npz"
    if os.path.exists(cache) and not refresh:
        d = np.load(cache)
        return dict(zip(d["frames"].tolist(), d["pts"]))
    det, n, t0, first = {}, 0, time.time(), None
    for i, img in frames(rec, cam):
        first = img if first is None else first
        n += 1
        pts = find_grid(img, cam)
        if pts is not None:
            det[i] = pts
    print(f"  {cam}: board found in {len(det)} of {n} frames ({(time.time() - t0) / max(n, 1):.2f} s/frame)")
    keys = sorted(det)
    np.savez(cache, frames=np.array(keys, int), pts=np.array([det[k] for k in keys]).reshape(-1, 44, 2))
    show = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR) if first.ndim == 2 else first.copy()
    show //= 3
    for k in keys:
        cv2.polylines(show, [np.int32(det[k])], False, (0, 255, 0), 1)
    cv2.imwrite(f"{OUT_DIR}/{rec}/found_{cam}.jpg", show, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return det


def main(rec):
    dl, dr = detect(rec, "dvs", refresh=True), detect(rec, "rgb", refresh=True)
    both = sorted(set(dl) & set(dr))
    print(f"{rec}: board in DVS (E2V) {len(dl)}, RGB {len(dr)}, both {len(both)} frames (every {STRIDE}th frame)")


if __name__ == "__main__":
    main(sys.argv[1])
