"""
How long does the zone need to be along the epipolar line? Compares the current range with the
label-free range and the other scenes' label range (labels inside, dense boxes inside, area).

Output: results/experiments/zones/zone_length/ (summary.json, images)
Run: python -m thesis.experiments.zones.zone_length
"""

import copy
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from thesis.data.dataset import RGB_W, RGB_H, read_frame
from thesis.zones.rectification import rect_dvs
from thesis.zones.zone import raw_to_rect
from thesis.zones.final_zones import SCENES, CORR, DISP_MARGIN, NEG_SHARE_MAX
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS, save
from thesis.tracking.rgb_reference_ids import OUT_DIR as RGB_IDS_DIR, outline, reference_records, zones
from thesis.tracking.dense_labels_check import DENSE_DIR, read_cvat
from thesis.tracking.dense_scores import CLIPS

OUT_DIR = "results/experiments/zones/zone_length"
RANGES = ("now", "labelfree", "others")
COLS = {"now": (255, 255, 255), "labelfree": (255, 255, 0), "others": (0, 200, 255)}  # BGR: white, cyan, orange
AREA_FRAMES, GRID = 80, 8
DENSE_STEP = 5


def records(recs_all, f):
    recs = defaultdict(list)
    for g in (f + K, f):
        for i, x in recs_all.get(g, {}).items():
            recs[i] += x
    return recs


def label_disparity(rect, rows, recs_all):
    """Disparity (rect px) of every clear label: DVS box of its insect at f-1, else f."""
    out = []
    for f, x1, y1, x2, y2, i, outcome in rows[:, :7]:
        if outcome != 0:
            continue
        r = recs_all.get(int(f) + K, {}).get(int(i)) or recs_all.get(int(f), {}).get(int(i))
        if not r:
            continue
        xd = rect_dvs(rect, [r[0]["c"]])[0, 0]
        x = raw_to_rect(rect, np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]))[0, 0]
        out.append(xd - x)
    return np.array(out)


def inside(zone, coef, rect, recs_all, boxes_per_frame):
    """Share of boxes whose centre has zone weight > 0.5 (max over all DVS insects of the frame)."""
    n, hit = 0, 0
    for f, boxes in boxes_per_frame.items():
        if not len(boxes):
            continue
        recs = [x for v in records(recs_all, f).values() for x in v]
        c = np.c_[np.clip((boxes[:, 0] + boxes[:, 2]) / 2, 0, RGB_W - 1), np.clip((boxes[:, 1] + boxes[:, 3]) / 2, 0, RGB_H - 1)]
        w = zone.weights(raw_to_rect(rect, c.astype(int).astype(float)), recs, coef, True)
        n += len(boxes)
        hit += int((w > 0.5).sum())
    return hit / max(n, 1), n


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    zs, rect, _ = zones(json.load(open(CUTS)))
    corr = json.load(open(CORR))
    d_far, d_near = 0.0, rect["fB_mm"] / 200.0
    sy, sx = np.mgrid[GRID // 2:RGB_H:GRID, GRID // 2:RGB_W:GRID]
    grid = raw_to_rect(rect, np.c_[sx.ravel(), sy.ravel()].astype(float))

    rows, recs_all, disp = {}, {}, {}
    for s in SCENES:
        rows[s] = np.load(f"{RGB_IDS_DIR}/rgb_ids/{s}.npz")["ids"]
        recs_all[s] = reference_records(s)
        disp[s] = label_disparity(rect, rows[s], recs_all[s])
    passed = [s for s in SCENES if corr[s]["negative_disparity_share"] <= NEG_SHARE_MAX]

    rng = {}
    for s in SCENES:
        zone = zs[s][0]
        now = (zone.d_lo, zone.d_hi)
        if s not in passed:
            rng[s] = dict(now=now, labelfree=now, others=now)
            continue
        p5, _, p95 = corr[s]["disparity_p5_p50_p95"]
        pool = np.concatenate([disp[o] for o in passed if o != s])
        rng[s] = dict(now=now, labelfree=(p5 - DISP_MARGIN, p95 + DISP_MARGIN),
                      others=(float(np.percentile(pool, 1)) - DISP_MARGIN, float(np.percentile(pool, 99)) + DISP_MARGIN))

    dense = defaultdict(dict)
    for clip in CLIPS:
        scene, r = clip.rsplit("_", 1)
        first = int(r.split("-")[0])
        d, _ = read_cvat(f"{DENSE_DIR}/{clip}/annotations.xml", first)
        for f in np.unique(d[:, 0]).astype(int)[::DENSE_STEP]:
            dense[scene][f] = d[d[:, 0] == f, 1:5]

    print(f"Along the line now: disparity {d_far:.0f} .. {d_near:.0f} rect px = 0.2 m .. infinity "
          f"({(d_near - d_far) * rect['to_rgb']:.0f} RGB px long, plus fall-off); 1 rect px = {rect['to_rgb']:.2f} RGB px\n")
    print("1. Where the labels sit (disparity of clear labels, rect px; position in the current band: 0 = infinity, "
          "1 = 0.2 m)")
    print(f"   {'scene':8s} {'labels':>6s} | {'p1':>6s} {'p5':>6s} {'p50':>6s} {'p95':>6s} {'p99':>6s} | "
          f"{'position p5-p95':>15s} | {'label-free matches p5-p50-p95':>29s}")
    for s in SCENES:
        d = disp[s]
        p = np.percentile(d, [1, 5, 50, 95, 99])
        lo, hi = rng[s]["now"]
        pos = (np.percentile(d, [5, 95]) - lo) / (hi - lo)
        lf = corr[s]["disparity_p5_p50_p95"]
        print(f"   {s:8s} {len(d):6d} | " + " ".join(f"{v:6.0f}" for v in p) + f" | {pos[0]:6.2f} - {pos[1]:5.2f} | "
              f"{lf[0]:9.0f} {lf[1]:9.0f} {lf[2]:9.0f}" + ("" if s in passed else "  (sign check failed)"))

    out = {}
    print("\n2. The three ranges on each scene (no label of the scene used to set its range)")
    print(f"   {'scene':8s} {'range':10s} | {'disparity':>13s} {'RGB px':>6s} | {'inside':>6s} {'dense':>6s} | "
          f"{'area %':>6s} {'x now':>5s}")
    for s in SCENES:
        zone0, coef = zs[s]
        labels = defaultdict(list)
        for r in rows[s]:
            labels[int(r[0])].append(r[1:5])
        labels = {f: np.array(b) for f, b in labels.items()}
        frames = sorted(labels)
        pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(AREA_FRAMES, len(frames)))]
        for name in RANGES:
            zone = copy.copy(zone0)
            zone.d_lo, zone.d_hi = rng[s][name]
            ins, n = inside(zone, coef, rect, recs_all[s], labels)
            dn, nd = inside(zone, coef, rect, recs_all[s], dense[s]) if s in dense else (np.nan, 0)
            area = np.mean([(zone.weights(grid, [x for v in records(recs_all[s], f).values() for x in v], coef, True)
                             > 0.5).mean() for f in pick])
            out[f"{s}/{name}"] = dict(d_lo=zone.d_lo, d_hi=zone.d_hi, inside=ins, labels=n, dense=dn, dense_boxes=nd,
                                      area=float(area))
            a0 = out[f"{s}/now"]["area"]
            print(f"   {s:8s} {name:10s} | {zone.d_lo:5.0f} .. {zone.d_hi:4.0f} {(zone.d_hi - zone.d_lo) * rect['to_rgb']:6.0f} | "
                  f"{100 * ins:6.1f} " + (f"{100 * dn:6.1f}" if nd else "     -") +
                  f" | {100 * area:6.2f} {area / a0 if a0 else np.nan:5.2f}", flush=True)
        print()
    print("   mean over the six scenes:")
    for name in RANGES:
        m = lambda k: np.nanmean([out[f"{s}/{name}"][k] for s in SCENES])
        print(f"   {name:10s}: inside {100 * m('inside'):5.1f} %, dense {100 * np.nanmean([out[f'{s}/{name}']['dense'] for s in dense]):5.1f} % "
              f"(4 clips), area {100 * m('area'):5.2f} % of the image")

    # near-camera insect of scene 6 (dense track #0, 1795-1819, up to 265 px)
    s = "6_h-h-h"
    d, _ = read_cvat(f"{DENSE_DIR}/{CLIPS[0]}/annotations.xml", 1700)
    big = d[(d[:, 5] == 0) & (d[:, 0] >= 1795)]
    near = {f: big[big[:, 0] == f, 1:5] for f in np.unique(big[:, 0]).astype(int)}
    print(f"\n3. Scene 6, the insect close to the camera (dense track #0, frames {int(big[:, 0].min())}-"
          f"{int(big[:, 0].max())}, {len(big)} boxes): share with zone weight > 0.5 at the centre")
    for name in RANGES:
        zone = copy.copy(zs[s][0])
        zone.d_lo, zone.d_hi = rng[s][name]
        print(f"   {name:10s}: {100 * inside(zone, zs[s][1], rect, recs_all[s], near)[0]:5.1f} %")
    json.dump(dict(ranges=rng, scores=out), open(f"{OUT_DIR}/summary.json", "w"), indent=1, default=float)

    # image 1: label disparities per scene with the three ranges
    W, H, lo_x, hi_x = 1200, 70, -100.0, 300.0
    X = lambda v: int((v - lo_x) / (hi_x - lo_x) * (W - 40)) + 20
    panels = []
    for s in SCENES:
        img = np.full((H, W, 3), 30, np.uint8)
        hist, edges = np.histogram(disp[s], bins=np.arange(lo_x, hi_x + 5, 5))
        for c, e in zip(hist, edges[:-1]):
            if c:
                cv2.rectangle(img, (X(e), H - 8), (X(e + 5) - 1, H - 8 - int(40 * c / hist.max())), (180, 180, 180), -1)
        for k, name in enumerate(RANGES):
            a, b = rng[s][name]
            y = 6 + 6 * k
            cv2.line(img, (X(max(a, lo_x)), y), (X(min(b, hi_x)), y), COLS[name], 3)
        cv2.putText(img, s, (8, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(img)
    axis = np.zeros((26, W, 3), np.uint8)
    for v in range(-100, 301, 50):
        cv2.line(axis, (X(v), 0), (X(v), 6), (255, 255, 255), 1)
        cv2.putText(axis, str(v), (X(v) - 12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    save(f"{OUT_DIR}/disparity.jpg", np.vstack(panels + [axis]),
         ["Where the insects sit along the epipolar line: disparity of every clear RGB label (rect px; 0 = infinity, "
          f"{d_near:.0f} = 0.2 m), one row per scene.",
          "Grey bars = number of labels per 5 px. Lines on top = the three ranges along the line: white = now, "
          "cyan = label-free (scene's own DVS-RGB matches),",
          "orange = other five scenes' labels. Scene 3: all three the same (sign check failed, zones/final_zones.py). 1 rect px = "
          f"{rect['to_rgb']:.2f} RGB px."])

    # image 2: one frame per scene with the zone outlines of the three ranges
    for s in SCENES:
        r = rows[s]
        f = int(np.bincount(r[:, 0].astype(int)).argmax())
        img = read_frame(s, "rgb", f)
        recs = [x for v in records(recs_all[s], f).values() for x in v]
        for name in RANGES:
            zone = copy.copy(zs[s][0])
            zone.d_lo, zone.d_hi = rng[s][name]
            outline(img, rect, zone, zs[s][1], recs, COLS[name])
        for x1, y1, x2, y2 in r[r[:, 0] == f, 1:5]:
            cv2.rectangle(img, (int(x1) - 6, int(y1) - 6), (int(x2) + 6, int(y2) + 6), (0, 0, 255), 2)
        save(f"{OUT_DIR}/{s}_zones.jpg", cv2.resize(img, (1280, 800)),
             [f"{s}: RGB frame {f} (the labelled frame with most labels). Zone outlines (weight 0.5) of all DVS "
              "insects of the frame, three ranges along the line:",
              "white = now (0.2 m .. infinity), cyan = label-free, orange = other five scenes' labels (overlapping "
              "lines hide each other). Red = my RGB labels (drawn 6 px larger).",
              "Image scaled from 1920 x 1200 to 1280 x 800."])

    print("\ninside = of 100 RGB labels, how many have their centre in a zone (weight > 0.5); dense = the same for "
          "the dense CVAT boxes (every 5th frame of the 4 clips).")
    print("area = share of the image covered by zones (weight > 0.5), mean over up to 80 labelled frames; x now = "
          "area / area now (0.5 = half as much image).")
    print("disparity = range along the line in rect px, RGB px = its length in the RGB image (plus the Gaussian "
          "fall-off at both ends).")


if __name__ == "__main__":
    main()
