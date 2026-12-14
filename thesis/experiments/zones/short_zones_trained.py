"""
experiments/zones/short_zones.py again with the thesis setup (reference detector, ignore regions,
YOLOv8l auto zones).

Output: results/experiments/zones/short_zones_trained/ (scores.json, zone_ranges.json)
Run: python -m thesis.experiments.zones.short_zones_trained
"""

import copy
import json
import os

import cv2
import numpy as np

from thesis.data import scene6 as s6
from thesis.zones import detector_zones as s17
from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H, load_rgb
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.common.scoring import evaluate
from thesis.motion.motion_maps import read_frames, motion_maps, peaks
from thesis.motion.reference_without_training import refine, dedupe, N_ZONE_PEAKS
from thesis.zones.final_zones import SCENES, CORR, NEG_SHARE_MAX, scene_stats, sigma_from
from thesis.tracking.rgb_reference_ids import OUT_DIR as RGB_IDS_DIR, reference_records
from thesis.experiments.zones.zone_length import label_disparity
from thesis.experiments.zones.short_zones import TARGET, near_margins, ranges

OUT_DIR = "results/experiments/zones/short_zones_trained"
IGNORE = "results/zones/final_zones/ignore"
V8_DET, _, _, V8_DIR = s17.CHAINS["yolov8l"]
V8_CORR = f"{V8_DIR}/auto_corrections.json"
SOURCES = ("human", "yolov8l")
VERSIONS = ("now", "short")
DEGRADATION_HUMAN = 0.845  # experiments/dvs_detector/degradation.py (detectors), mean AP circle with ignore


def box_array(preds):
    return np.array([[x - w / 2, y - h / 2, x + w / 2, y + h / 2, c] for x, y, w, h, c in preds]).reshape(-1, 5)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    grid = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    corr = {"human": json.load(open(CORR)), "yolov8l": json.load(open(V8_CORR))}
    s17.DET_PATTERN = V8_DET
    v8 = {s: s17.records(s17.detections(s)[0], corr["yolov8l"][s]["confidence_cutoff"]) for s in SCENES}

    disp = {s: label_disparity(rect, np.load(f"{RGB_IDS_DIR}/rgb_ids/{s}.npz")["ids"], reference_records(s))
            for s in SCENES}
    rng, near = {}, {}
    print(f"Short zone: p5 - 20 .. p95 + NEAR (rect px); NEAR keeps {TARGET:.0f} % of the other five scenes' labels\n")
    print(f"   {'scene':8s} {'source':7s} | {'p5':>5s} {'p95':>5s} {'NEAR':>5s} | {'now (rect px)':>13s} | "
          f"{'short (rect px)':>15s} | own labels on the line now / short")
    for src in SOURCES:
        passed = [s for s in SCENES if corr[src][s]["negative_disparity_share"] <= NEG_SHARE_MAX]
        near[src] = near_margins(disp, corr[src], passed)
        rng[src] = ranges(rect, corr[src], near[src])
        for s in SCENES:
            (a0, b0), (a1, b1) = rng[src][s]["now"], rng[src][s]["short"]
            p5, _, p95 = corr[src][s]["disparity_p5_p50_p95"]
            on = lambda a, b: 100 * np.mean((disp[s] >= a) & (disp[s] <= b))
            print(f"   {s:8s} {src:7s} | {p5:5.0f} {p95:5.0f} " + (f"{near[src][s]:5.0f}" if s in near[src] else "    -") +
                  f" | {a0:5.0f} .. {b0:4.0f} | {a1:7.0f} .. {b1:4.0f} | {on(a0, b0):15.1f} / {on(a1, b1):5.1f}"
                  + ("" if s in passed else "   (sign check failed: unchanged)"))
        print()
    json.dump(dict(target_percent=TARGET, near_margin=near, ranges=rng), open(f"{OUT_DIR}/zone_ranges.json", "w"), indent=1)

    stats = {src: {s: scene_stats(rect, human[s], rgb[s], np.array(corr[src][s]["coef_rect_px"])) for s in SCENES}
             for src in SOURCES}
    masks6 = s6.load_masks("rgb")
    gts, preds, info = {}, {(src, v): {} for src in SOURCES for v in VERSIONS}, {}
    for scene in SCENES:
        others = [s for s in SCENES if s != scene]
        zone, coef, ratio = {}, {}, {}
        for src in SOURCES:
            coef[src] = np.array(corr[src][scene]["coef_rect_px"])
            ratio[src] = float(np.median(np.concatenate([stats[src][s][2] for s in others])))
            base = Zone(rect, *sigma_from(np.concatenate([stats[src][s][0] for s in others]),
                                          np.concatenate([stats[src][s][1] for s in others])), optics)
            for v in VERSIONS:
                zone[(src, v)] = copy.copy(base)
                zone[(src, v)].d_lo, zone[(src, v)].d_hi = rng[src][scene][v]
        cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cov = {k: [] for k in zone}
        area = {k: [] for k in zone}
        for f in sorted(f for f in rgb[scene] if rgb[scene][f]):
            stem = f"{scene}_frame_{f:06d}"
            boxes = rgb[scene][f]
            gts[stem] = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3], 1.0] for b in boxes])
            m = motion_maps(read_frames(cap, f, n_video))["median"]
            if scene == s6.SCENE:
                for mk in masks6.values():
                    if any(q in mk["frames"] for q in range(f - 10, f + 11)):
                        m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
            cx = np.clip([int(b[0] + b[2] / 2) for b in boxes], 0, RGB_W - 1)
            cy = np.clip([int(b[1] + b[3] / 2) for b in boxes], 0, RGB_H - 1)
            recs = {"human": human[scene].get(f + s17.K, []),
                    "yolov8l": v8[scene].get(f + s17.K, []) + v8[scene].get(f, [])}
            for (src, v), z in zone.items():
                w_zone, pr = np.zeros((RGB_H, RGB_W)), []
                for r in recs[src]:
                    w = z.weights(grid, [r], coef[src], True).reshape(RGB_H, RGB_W)
                    w_zone = np.maximum(w_zone, w)
                    bw, bh = r["box"][2] * ratio[src], r["box"][3] * ratio[src]
                    pr += [(*refine(m, x, y, max(bw, bh, 8)), bw, bh, m[y, x] / 255)
                           for x, y in peaks(m, w > 0.5, N_ZONE_PEAKS) if m[y, x] > 0]
                preds[(src, v)][stem] = box_array(dedupe(pr))
                cov[(src, v)] += list(w_zone[cy, cx] > 0.5)
                area[(src, v)].append(np.mean(w_zone > 0.5))
        cap.release()
        info[scene] = {k: (float(np.mean(cov[k])), float(np.mean(area[k]))) for k in zone}
        print(f"{scene} done", flush=True)

    out = {}
    print("\nDetector without training (experiments/dvs_detector/degradation.py version), full -> short zone (all labelled RGB frames)")
    print(f"{'scene':8s} {'source':7s} | {'label in zone %':>15s} | {'zone area %':>13s} | {'AP circle+ign':>15s} | "
          f"{'AP circle':>15s} | {'AP IoU':>15s}")
    for src in SOURCES:
        for scene in SCENES:
            gt = {s: b for s, b in gts.items() if s.startswith(scene + "_frame_")}
            r = {}
            for v in VERSIONS:
                pr = {s: preds[(src, v)][s] for s in gt}
                a = evaluate(pr, gt)[0]["all"]
                b = evaluate(pr, gt, IGNORE)[0]["all"]
                r[v] = dict(in_zone=info[scene][(src, v)][0], area=info[scene][(src, v)][1], ap_ignore=b["ap_circle"],
                            ap_circle=a["ap_circle"], ap_iou=b["ap_iou"])
            out[f"{scene}/{src}"] = r
            c = lambda k: f"{r['now'][k]:6.3f} -> {r['short'][k]:5.3f}"
            print(f"{scene:8s} {src:7s} | {100 * r['now']['in_zone']:6.1f} -> {100 * r['short']['in_zone']:5.1f} | "
                  f"{100 * r['now']['area']:4.2f} -> {100 * r['short']['area']:4.2f} | {c('ap_ignore')} | "
                  f"{c('ap_circle')} | {c('ap_iou')}", flush=True)
        mm = lambda v, k: np.mean([out[f"{s}/{src}"][v][k] for s in SCENES])
        print(f"{'mean':8s} {src:7s} | {100 * mm('now', 'in_zone'):6.1f} -> {100 * mm('short', 'in_zone'):5.1f} | "
              f"{100 * mm('now', 'area'):4.2f} -> {100 * mm('short', 'area'):4.2f} | "
              f"{mm('now', 'ap_ignore'):6.3f} -> {mm('short', 'ap_ignore'):5.3f} | "
              f"{mm('now', 'ap_circle'):6.3f} -> {mm('short', 'ap_circle'):5.3f} | "
              f"{mm('now', 'ap_iou'):6.3f} -> {mm('short', 'ap_iou'):5.3f}\n")
    hum = np.mean([out[f"{s}/human"]["now"]["ap_ignore"] for s in SCENES])
    print(f"Check: human / full zone, AP circle with ignore = {hum:.3f} (experiments/dvs_detector/degradation.py: {DEGRADATION_HUMAN:.3f})")
    json.dump(out, open(f"{OUT_DIR}/scores.json", "w"), indent=1, default=float)
    print("label in zone = share of RGB labels with their centre in a zone (weight > 0.5); zone area = share of the "
          "image inside a zone, mean over the labelled frames.")
    print("AP circle+ign = AP, circle rule, with the zones/final_zones.py ignore regions (as in Results); AP circle = without; "
          "AP IoU = IoU >= 0.5, with ignore.")
    print("human = certain human DVS boxes at f-1; yolov8l = YOLOv8l seed 0 above its F2 cut-off at f-1 and f.")


if __name__ == "__main__":
    main()
