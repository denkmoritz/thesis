"""
Peak helpers of the detector without training: the N_ZONE_PEAKS strongest motion peaks inside
each DVS insect's zone. Library module, nothing to run.
"""

import numpy as np

from thesis.zones.epipolar_line import RGB_W, RGB_H
from thesis.motion.motion_maps import PEAK_SEP

N_ZONE_PEAKS = 3


def refine(m, x, y, half):
    """Centre of the motion blob around a peak (weighted mean in a small window)."""
    x0, x1 = max(0, int(x - half)), min(RGB_W, int(x + half) + 1)
    y0, y1 = max(0, int(y - half)), min(RGB_H, int(y + half) + 1)
    w = m[y0:y1, x0:x1].astype(np.float64) ** 2
    if w.sum() == 0:
        return float(x), float(y)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())


def dedupe(preds):
    """Keep the strongest of predictions closer than half the peak distance (overlapping zones)."""
    keep = []
    for p in sorted(preds, key=lambda p: -p[4]):
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > PEAK_SEP / 2 for q in keep):
            keep.append(p)
    return keep
