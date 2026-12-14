"""
Data for the tracking timeline figure (notebooks/results_tracking.ipynb): per-frame match events per
reference insect before and after joining (seed 0), and DVS crops for scene 3.

Output: results/figure_data/tracking_data.npz
Run: python -m thesis.figures.tracking_timeline_data
"""


import json
import os

import numpy as np

OUT = "results/figure_data/"
DATA = OUT + "tracking_data.npz"
SCENES = ["1_l-l-l", "2_l-h-l", "3_m-h-h", "4_m-m-h", "5_h-l-h", "6_h-h-h"]
FIG_SCENE = "3_m-h-h"
JOIN = (145, 261)  # the tracking/joining.py join shown in results/tracking/joining/3_m-h-h_join.jpg
CROP = (120, 75)  # DVS px


def dump():
    from thesis.tracking import scores as s24
    from thesis.data.dataset import read_frame
    from thesis.zones.detector_zones import detections
    from thesis.tracking.tracker import TIMES
    from thesis.tracking.joining import as_hyps, stitch

    times = np.load(TIMES)
    cut = json.load(open(f"{s24.OUT_DIR}/cutoffs.json"))
    s25 = json.load(open("results/tracking/joining/scores.json"))
    out = {}
    for s in SCENES:
        ref = s24.reference(s)
        n_video = int(detections(s)[1])
        tr = np.load(f"{s24.TRACKS}/{s}.npz")["tracks"]
        tr0 = tr[tr[:, 5] >= cut["a"][s]["tracker"]]
        st = s25[f"{s}/a/all"]["settings"]
        tr1, _ = stitch(tr0, times[s], st["MAX_GAP"], st["DIST"])
        for tag, t in (("before", tr0), ("after", tr1)):
            res, acc = s24.evaluate(ref, as_hyps(t), range(n_video))
            ev = acc.mot_events.reset_index()
            ev = ev[ev.Type.isin(["MATCH", "SWITCH", "MISS"])]
            hid = np.array([-1 if t_ == "MISS" else int(h) for h, t_ in zip(ev.HId, ev.Type)])
            out[f"{s}|{tag}"] = np.c_[ev.FrameId.astype(int), ev.OId.astype(int), hid]
            out[f"{s}|{tag}|idf1"] = np.array(res["idf1"])
            print(f"{s} {tag}: IDF1 {100 * res['idf1']:.1f} %", flush=True)
        out[f"{s}|times"] = times[s]
        if s == FIG_SCENE:
            out.update(examples(s, tr0, tr1, read_frame))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(DATA, **out)
    print("wrote", DATA)


def crop_at(img, cx, cy, w=CROP[0], h=CROP[1]):
    w, h = int(w), int(h)
    x0 = int(np.clip(round(cx - w / 2), 0, img.shape[1] - w))
    y0 = int(np.clip(round(cy - h / 2), 0, img.shape[0] - h))
    return img[y0:y0 + h, x0:x0 + w, ::-1].copy(), x0, y0


def examples(s, tr0, tr1, read_frame):
    """Crops for the figure: a track with a filled-in gap, and the join JOIN."""
    out = {}
    # tracker: a filled-in run of 2-6 frames on a track that travels far within +-PAD rows around it
    PAD = 20
    best = None
    for i in np.unique(tr0[:, 6]):
        k = tr0[tr0[:, 6] == i]
        k = k[np.argsort(k[:, 0])]
        runs = np.flatnonzero(np.diff(np.r_[1, k[:, 7], 1]) != 0).reshape(-1, 2)  # filled runs [start, end)
        for a, b in runs:
            if 2 <= b - a <= 6 and a >= PAD and b + PAD <= len(k):
                w = k[a - PAD:b + PAD]
                c = (w[:, 1:3] + w[:, 3:5]) / 2
                travel = np.hypot(*np.ptp(c, 0))
                size = np.median(np.sqrt((w[:, 3] - w[:, 1]) * (w[:, 4] - w[:, 2])))
                if travel < 200 and (best is None or travel / size > best[0]):
                    best = (travel / size, k, a, b)
    _, k, a, b = best
    path = k[a - PAD:b + PAD]
    pc = (path[:, 1:3] + path[:, 3:5]) / 2
    lo, hi = pc.min(0), pc.max(0)
    pw = max(hi[0] - lo[0] + 40, 1.6 * (hi[1] - lo[1] + 25), 64)
    img, x0, y0 = crop_at(read_frame(s, "dvs", int(k[b, 0])), *(lo + hi) / 2, pw, pw / 1.6)
    out["track_path_img"] = img
    out["track_path"] = np.c_[pc - [x0, y0], path[:, 7]]
    picks = [a - 2, a - 1, (a + b) // 2, b, b + 1]
    for j, r in enumerate(k[picks]):
        c = (r[1:3] + r[3:5]) / 2
        img, x0, y0 = crop_at(read_frame(s, "dvs", int(r[0])), *c, 48, 30)
        out[f"track_{j}"] = img
        out[f"track_{j}_box"] = np.r_[r[0], r[1:5] - [x0, y0, x0, y0], r[7]]
    out["track_info"] = np.array([k[0, 6], path[0, 0], path[-1, 0], b - a, k[a - 1, 0]])

    # join: last detection of piece A, middle of the gap, first detection of piece B
    pa, pb = (tr0[(tr0[:, 6] == p) & (tr0[:, 7] == 1)] for p in JOIN)
    f0, f1 = int(pa[:, 0].max()), int(pb[:, 0].min())
    mid = (f0 + f1) // 2
    ba, bb = pa[pa[:, 0] == f0][0], pb[pb[:, 0] == f1][0]
    bm = tr1[(tr1[:, 0] == mid) & (tr1[:, 9] == JOIN[0])][0]
    cx = (ba[1] + ba[3] + bb[1] + bb[3]) / 4
    cy = (ba[2] + ba[4] + bb[2] + bb[4]) / 4
    for j, (f, r) in enumerate(((f0, ba), (mid, bm), (f1, bb))):
        img, x0, y0 = crop_at(read_frame(s, "dvs", f), cx, cy, 64, 40)
        out[f"join_{j}"] = img
        out[f"join_{j}_box"] = np.r_[f, r[1:5] - [x0, y0, x0, y0], r[7]]
    out["join_info"] = np.array([f0, f1, int(bm[6])])
    return out


# ---------------------------------------------------------------- part 2: plots (training venv)


if __name__ == "__main__":
    dump()
