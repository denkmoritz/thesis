"""
Find the RGB exposures in the trigger events of a per-day calibration .raw file
(duplicate pulses removed, exposure = start edge -> next end edge).

Output: results/experiments/calibration_per_day/frames/<rec>/triggers.npy, exposures.npy (start_us, end_us)
Needs OpenEB 5.2.0 (metavision_core), e.g.:
  docker run --rm -v "$PWD/data/calibration_days":/data:ro -v "$PWD":/work -w /work \
    <OpenEB 5.2.0 image> python -m thesis.experiments.calibration_per_day.triggers 2022-10-04_16-18-06
"""

import os
import sys

import cv2
import numpy as np
from metavision_core.event_io import EventsIterator

SRC = "/data"
OUT_DIR = "results/experiments/calibration_per_day/frames"
MIN_PERIOD = 5_000  # us; half the 10 ms RGB period


def read_triggers(path):
    it = EventsIterator(path, mode="delta_t", delta_t=1_000_000)
    n_cd, last_t = 0, 0
    for ev in it:
        n_cd += ev.size
        if ev.size:
            last_t = int(ev["t"][-1])
    trig = it.event_ext_trigger_buffer  # copied by the iterator at the end; the reader's buffer is freed
    return trig, n_cd, last_t


def gaps(t, p, a, b):
    """Times from each edge of polarity a to the next edge of polarity b."""
    ta, tb = t[p == a], t[p == b]
    j = np.searchsorted(tb, ta, side="right")
    ok = j < len(tb)
    return tb[j[ok]] - ta[ok]


def drop_zero_pulses(t, p):
    """Mask without the pairs of opposite edges that lie within 1 us of each other."""
    keep, i = np.ones(len(t), bool), 0
    while i < len(t) - 1:
        if t[i + 1] - t[i] <= 1 and p[i] != p[i + 1]:
            keep[i] = keep[i + 1] = False
            i += 2
        else:
            i += 1
    return keep


def describe(name, d):
    if not len(d):
        return f"  {name:22s} none"
    q = np.percentile(d, [1, 5, 50, 95, 99])
    return (f"  {name:22s} n {len(d):6d}  p1 {q[0]:8.0f}  p5 {q[1]:8.0f}  median {q[2]:8.0f}  "
            f"p95 {q[3]:8.0f}  p99 {q[4]:8.0f} us")


def main(rec):
    out = f"{OUT_DIR}/{rec}"
    os.makedirs(out, exist_ok=True)
    trig, n_cd, last_t = read_triggers(f"{SRC}/{rec}.raw")
    np.save(f"{out}/triggers.npy", trig)
    n_rgb = int(cv2.VideoCapture(f"{SRC}/{rec}_rgb.mp4").get(cv2.CAP_PROP_FRAME_COUNT))
    t, p = trig["t"].astype(np.int64), trig["p"].astype(int)
    print(f"{rec}: {n_cd:,} CD events up to t = {last_t / 1e6:.1f} s; {len(trig)} trigger events, "
          f"ids {np.unique(trig['id']).tolist()}, RGB video {n_rgb} frames")
    print(f"  polarity 0: {np.sum(p == 0)}   polarity 1: {np.sum(p == 1)}   "
          f"first {t[0] / 1e6:.3f} s, last {t[-1] / 1e6:.3f} s")
    same = np.sum(p[1:] == p[:-1])
    print(f"  consecutive edges with the same polarity: {same}")
    for a in (0, 1):
        print(describe(f"period p{a} -> p{a}", np.diff(t[p == a])))
    for a, b in ((0, 1), (1, 0)):
        print(describe(f"gap p{a} -> p{b}", gaps(t, p, a, b)))

    keep = drop_zero_pulses(t, p)
    t, p = t[keep], p[keep]
    print(f"  zero-length pulses removed: {np.sum(~keep) // 2};  left p0 {np.sum(p == 0)}, p1 {np.sum(p == 1)}, "
          f"consecutive same polarity {np.sum(p[1:] == p[:-1])}")
    for a in (0, 1):
        print(f"  p{a} edges closer than {MIN_PERIOD} us to the previous p{a}: {np.sum(np.diff(t[p == a]) < MIN_PERIOD)}")
    spread = {a: np.subtract(*np.percentile(np.diff(t[p == a]), [99, 1])) for a in (0, 1)}
    start = 1  # group convention; with auto exposure only this edge stays regular
    print(f"  period spread p99-p1: p0 {spread[0]:.0f} us, p1 {spread[1]:.0f} us -> exposure start = p1"
          f"{'' if spread[1] <= spread[0] + 2 else '  (p0 is MORE regular, check!)'}")
    for a in (0, 1):
        print(describe(f"period p{a} -> p{a}", np.diff(t[p == a])))

    ts, te = t[p == start], t[p == 1 - start]
    j = np.searchsorted(te, ts, side="right")
    ok = j < len(te)
    exp = np.c_[ts[ok], te[j[ok]]]
    print(f"  exposures p{start} -> p{1 - start}: {len(exp)}  ({np.sum(~ok)} start edge(s) at the end without an end)")
    print(describe("exposure length", exp[:, 1] - exp[:, 0]))
    print(describe("start-to-start", np.diff(exp[:, 0])))
    print(f"  kept exposures {len(exp)} vs RGB frames {n_rgb}: "
          f"{'EQUAL' if len(exp) == n_rgb else f'DIFFERENT by {len(exp) - n_rgb:+d}'}")
    np.save(f"{out}/exposures.npy", exp)


if __name__ == "__main__":
    main(sys.argv[1])
