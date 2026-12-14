"""
Motion maps of the RGB video: prev, three1, three5 and median (background model, used by the pipeline).
Library module, nothing to run.
"""

import cv2
import numpy as np

OFFSETS = sorted({-10, -8, -6, -5, -4, -2, -1, 0, 1, 2, 4, 5, 6, 8, 10})
MEDIAN_OFFSETS = list(range(-10, 11, 2))
MAPS = ["prev", "three1", "three5", "median"]
PEAK_SEP = 25
MIN_PIECE = 50  # px


def read_frames(cap, f, n_video):
    """Blurred frames f + offset for all OFFSETS (None if outside the video), read in one pass."""
    start = max(0, f + OFFSETS[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = {}
    for i in range(start, min(n_video - 1, f + OFFSETS[-1]) + 1):
        ok, img = cap.read()
        if not ok:
            break
        if i - f in OFFSETS:
            frames[i - f] = img
    return frames


def diff(a, b):
    return cv2.absdiff(a, b).max(axis=2)


def motion_maps(frames):
    blur = {k: cv2.GaussianBlur(v, (0, 0), 1.5) for k, v in frames.items()}
    out = {}
    if -1 in blur:
        out["prev"] = diff(blur[0], blur[-1])
    for name, g in (("three1", 1), ("three5", 5)):
        if -g in blur and g in blur:
            out[name] = np.minimum(diff(blur[0], blur[-g]), diff(blur[0], blur[g]))
    stack = [blur[k] for k in MEDIAN_OFFSETS if k in blur]
    if len(stack) >= 5:  # at the very start / end of a video only one side is available
        out["median"] = diff(blur[0], np.median(np.stack(stack), axis=0).astype(np.uint8))
    return {k: cv2.blur(v, (5, 5)) for k, v in out.items()}


def peaks(m, piece, n=3):
    """The n strongest positions of map m inside the zone piece, at least PEAK_SEP px apart: (x, y)."""
    v = np.where(piece, m.astype(np.float32), -1.0)
    out = []
    for _ in range(n):
        y, x = np.unravel_index(int(v.argmax()), v.shape)
        if v[y, x] < 0:
            break
        out.append((x, y))
        cv2.circle(v, (int(x), int(y)), PEAK_SEP, -1.0, -1)
    return out
