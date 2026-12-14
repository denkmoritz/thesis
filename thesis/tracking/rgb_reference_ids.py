"""
Insect IDs for the RGB labels, carried from the DVS reference IDs (tracking/reference_ids.py) by the zone.

Each label gets the insect with zone weight > INSIDE at its centre (one-to-one per frame);
outcome clear, ambiguous or no ID.

Output: results/tracking/rgb_reference_ids/rgb_ids/<scene>.npz
  ids (n, 8) = frame, x1, y1, x2, y2, insect ID (-1 = none), outcome (0 clear, 1 ambiguous, 2 none), zone weight
Run: python -m thesis.tracking.rgb_reference_ids
"""

import json
import os
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from thesis.data.dataset import RGB_W, RGB_H, load_rgb, center, read_frame
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.zones.final_zones import SCENES, Z_NEAR, NEG_SHARE_MAX, DISP_MARGIN, scene_stats, sigma_from
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS, TIMES, save
from thesis.tracking.reference_ids import OUT_DIR as IDS_DIR, colour

OUT_DIR = "results/tracking/rgb_reference_ids"
INSIDE = 0.2  # zone weight for a candidate insect (below 0.5: only decides which insect a label belongs to)
MAP_STEP = 4  # zone outline drawn from every 4th RGB pixel


def zones(cuts):
    """Per scene: (zone, row correction), built as in tracking/choose_settings.py zone_check(); plus rect and the RGB labels."""
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    coef = {s: np.array(cuts[s]["coef_rect_px"]) for s in SCENES}
    stats = {s: scene_stats(rect, human[s], rgb[s], coef[s]) for s in SCENES}
    out = {}
    for scene in SCENES:
        others = [s for s in SCENES if s != scene]
        zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                      np.concatenate([stats[s][1] for s in others])), optics)
        if cuts[scene]["negative_disparity_share"] > NEG_SHARE_MAX:
            p5, _, p95 = cuts[scene]["disparity_p5_p50_p95"]
            zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
        else:
            zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
        out[scene] = (zone, coef[scene])
    return out, rect, rgb


def reference_records(scene):
    """DVS frame -> {insect ID: [records]} from the tracking/reference_ids.py reference (all boxes)."""
    rows = np.load(f"{IDS_DIR}/ids/{scene}.npz")["ids"]
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        x1, y1, x2, y2 = r[1:5]
        out[int(r[0])][int(r[5])].append(dict(box=(x1, y1, x2 - x1, y2 - y1), c=((x1 + x2) / 2, (y1 + y2) / 2)))
    return out


def assign(rect, zone, coef, labels, recs):
    """IDs, outcomes and weights for the labels of one frame. recs = {insect ID: [records]}."""
    ids = sorted(recs)
    px = [[int(np.clip(v, 0, lim - 1)) for v, lim in zip(center(b), (RGB_W, RGB_H))] for b in labels]
    pts = raw_to_rect(rect, np.array(px, float))  # label centre pixel, as in zones/detector_zones.py
    w = np.array([zone.weights(pts, recs[i], coef, True) for i in ids]).reshape(len(ids), len(labels)).T
    n_cand = (w > INSIDE).sum(1)
    out_id, outcome, out_w = np.full(len(labels), -1), np.where(n_cand == 0, 2, np.where(n_cand == 1, 0, 1)), \
        np.zeros(len(labels))
    if len(ids):
        for i, j in zip(*linear_sum_assignment(-np.where(w > INSIDE, w, 0))):
            if w[i, j] > INSIDE:
                out_id[i], out_w[i] = ids[j], w[i, j]
    outcome[(out_id == -1) & (n_cand > 0)] = 2  # all its candidates were taken by other labels
    return out_id, outcome, out_w


def outline(img, rect, zone, coef, recs, col):
    """Draw the 0.5 outline of a zone into the RGB image."""
    sy, sx = np.mgrid[0:RGB_H:MAP_STEP, 0:RGB_W:MAP_STEP]
    w = zone.weights(raw_to_rect(rect, np.c_[sx.ravel(), sy.ravel()]), recs, coef, True).reshape(sx.shape)
    mask = cv2.resize((w > 0.5).astype(np.uint8), (RGB_W, RGB_H), interpolation=cv2.INTER_NEAREST)
    cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnt, -1, col, 2)  # drawn at 0.5, the zone as used for fusion


def image(path, scene, f, rows, rect, zone, coef, recs, title):
    img = read_frame(scene, "rgb", f)
    for i in sorted(recs):
        outline(img, rect, zone, coef, recs[i], colour(i))
    for r in rows[rows[:, 0] == f]:
        x1, y1, x2, y2 = r[1:5].astype(int)
        col = colour(int(r[5])) if r[5] >= 0 else (255, 255, 255)
        pad = 10
        cv2.rectangle(img, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), col, 2)
        tag = f"{int(r[5])}" if r[5] >= 0 else "none"
        tag += "?" if r[6] == 1 else ""
        cv2.putText(img, tag, (x2 + pad + 4, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    img = cv2.resize(img, (1280, 800))
    save(path, img, [title,
                     "Lines = outline (weight 0.5) of each reference insect's zone, from its human DVS boxes at DVS "
                     "frames f-1 and f; one colour per insect.",
                     "Box (drawn 10 px larger) = my RGB label, coloured and numbered with the insect it got.",
                     "'?' = ambiguous (weight > 0.2 in two zones); white 'none' = in no zone.",
                     "Image scaled from 1920 x 1200 to 1280 x 800."])


def main():
    os.makedirs(f"{OUT_DIR}/rgb_ids", exist_ok=True)
    cuts, times = json.load(open(CUTS)), np.load(TIMES)
    zs, rect, rgb = zones(cuts)
    print(f"Each RGB label gets the reference insect (tracking/reference_ids.py) whose zone holds its centre (weight > {INSIDE}); "
          "one-to-one per frame\n")
    print(f"{'scene':8s} | {'frames':>6s} {'labels':>6s} | {'clear':>11s} {'ambiguous':>11s} {'no ID':>11s} | "
          f"{'insects':>7s} | {'labelled frames per insect':>26s} | {'step between them':>17s}")
    summary = {}
    for scene in SCENES:
        zone, coef = zs[scene]
        recs_all = reference_records(scene)
        rows = []
        frames = sorted(f for f in rgb[scene] if rgb[scene][f])
        for f in frames:
            recs = defaultdict(list)
            for g in (f + K, f):
                for i, r in recs_all.get(g, {}).items():
                    recs[i] += r
            labels = rgb[scene][f]
            ids, outcome, w = assign(rect, zone, coef, labels, recs)
            for b, i, o, ww in zip(labels, ids, outcome, w):
                rows.append([f, b[0], b[1], b[0] + b[2], b[1] + b[3], i, o, ww])
        rows = np.array(rows).reshape(-1, 8)
        np.savez_compressed(f"{OUT_DIR}/rgb_ids/{scene}.npz", ids=rows)

        n = len(rows)
        cnt = [int(np.sum(rows[:, 6] == k)) for k in (0, 1, 2)]
        insects = np.unique(rows[rows[:, 5] >= 0, 5])
        per = [np.unique(rows[rows[:, 5] == i, 0]) for i in insects]
        n_per = np.array([len(p) for p in per])
        steps = np.concatenate([np.diff(times[scene][p.astype(int)]) for p in per if len(p) > 1] or [np.zeros(0)])
        print(f"{scene:8s} | {len(frames):6d} {n:6d} | " +
              " ".join(f"{c:5d} {100 * c / max(n, 1):4.0f}%" for c in cnt) +
              f" | {len(insects):7d} | median {np.median(n_per) if len(n_per) else 0:4.0f}, max {n_per.max() if len(n_per) else 0:4d}"
              f"       | median {np.median(steps) if len(steps) else 0:5.2f} s")
        summary[scene] = dict(frames=len(frames), labels=n, clear=cnt[0], ambiguous=cnt[1], no_id=cnt[2],
                              insects=int(len(insects)), frames_per_insect=n_per.tolist(),
                              median_step_s=float(np.median(steps)) if len(steps) else None)

        def recs_at(f):
            r = defaultdict(list)
            for g in (f + K, f):
                for i, x in recs_all.get(g, {}).items():
                    r[i] += x
            return r

        per_frame = np.bincount(rows[:, 0].astype(int))
        f = int(per_frame.argmax())
        image(f"{OUT_DIR}/{scene}_ids.jpg", scene, f, rows, rect, zone, coef, recs_at(f),
              f"{scene}: RGB frame {f} (the labelled frame with most labels: {per_frame[f]}) with the insect ID "
              f"each label got.")
        amb = rows[rows[:, 6] == 1]
        if len(amb):
            f = int(amb[0, 0])
            image(f"{OUT_DIR}/{scene}_ambiguous.jpg", scene, f, rows, rect, zone, coef, recs_at(f),
                  f"{scene}: RGB frame {f}, a frame with an ambiguous label ({len(amb)} ambiguous labels in the "
                  f"scene).")
    json.dump(summary, open(f"{OUT_DIR}/summary.json", "w"), indent=1)
    print("\nclear = the label lies in the zone of exactly one insect; ambiguous = in the zones of two or more "
          "(one is picked, it may be wrong); no ID = in no zone, or its insect went to another label.")
    print("insects = reference insects that got at least one RGB label; labelled frames per insect = how many "
          "labelled RGB frames show it (an RGB track can only be scored there); step = time between two labelled "
          "frames of the same insect.")


if __name__ == "__main__":
    main()
