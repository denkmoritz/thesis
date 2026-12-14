"""
Shorter zones along the epipolar line: d_lo = p5 - 20, d_hi = p95 + NEAR from the scene's own
label-free matches, NEAR chosen on the other five scenes; human and auto zones, detector without training.

Output: results/experiments/zones/short_zones/ (zone_ranges.json, scores.json, images)
Run: python -m thesis.experiments.zones.short_zones
"""

import copy
import json
import os

import cv2
import numpy as np

from thesis.data import scene6 as s6
from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H, load_rgb, read_frame
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.common.scoring import evaluate, load_dir
from thesis.motion.motion_maps import read_frames, motion_maps, peaks
from thesis.zones.final_zones import SCENES, CORR, DISP_MARGIN, NEG_SHARE_MAX, Z_NEAR, scene_stats, sigma_from
from thesis.zones.detector_zones import K, N_PEAKS, blob_box, dedupe, detections, records
from thesis.tracking.tracker import save
from thesis.tracking.rgb_reference_ids import OUT_DIR as RGB_IDS_DIR, outline, reference_records
from thesis.experiments.zones.zone_length import label_disparity

OUT_DIR = "results/experiments/zones/short_zones"
AUTO_CORR = "results/zones/detector_zones/auto_corrections.json"
DETECTOR_ZONES_PRED = "results/zones/detector_zones/zone_motion/labels"
IGNORE = "results/zones/final_zones/ignore"
TARGET = 95.0  # % of the other five scenes' labels kept on the line
SOURCES = ("human", "auto")
VERSIONS = ("now", "short")


def near_margins(disp, corr, passed):
    """NEAR per left-out scene: TARGET percentile of (label disparity - own p95), other five scenes pooled."""
    excess = {s: disp[s] - corr[s]["disparity_p5_p50_p95"][2] for s in passed}
    return {s: float(np.percentile(np.concatenate([excess[o] for o in passed if o != s]), TARGET)) for s in passed}


def ranges(rect, corr, near):
    out = {}
    for s in SCENES:
        p5, _, p95 = corr[s]["disparity_p5_p50_p95"]
        if corr[s]["negative_disparity_share"] > NEG_SHARE_MAX:
            now = short = (p5 - DISP_MARGIN, p95 + DISP_MARGIN)
        else:
            now, short = (0.0, rect["fB_mm"] / Z_NEAR), (p5 - DISP_MARGIN, p95 + near[s])
        out[s] = dict(now=now, short=short)
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    grid = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    corr = {"human": json.load(open(CORR)), "auto": json.load(open(AUTO_CORR))}
    auto = {s: records(detections(s)[0], corr["auto"][s]["confidence_cutoff"]) for s in SCENES}

    disp = {s: label_disparity(rect, np.load(f"{RGB_IDS_DIR}/rgb_ids/{s}.npz")["ids"], reference_records(s))
            for s in SCENES}
    rng, near = {}, {}
    print(f"Near-end margin: the smallest that keeps {TARGET:.0f} % of the other five scenes' labels on the line "
          "(label disparity - that scene's own p95 of the label-free matches)\n")
    print(f"   {'scene':8s} {'source':6s} | {'p5':>5s} {'p95':>5s} {'NEAR':>5s} | {'now (rect px)':>13s} {'RGB px':>6s} | "
          f"{'short (rect px)':>15s} {'RGB px':>6s} | {'own labels on the line now / short':>34s}")
    for src in SOURCES:
        passed = [s for s in SCENES if corr[src][s]["negative_disparity_share"] <= NEG_SHARE_MAX]
        near[src] = near_margins(disp, corr[src], passed)
        rng[src] = ranges(rect, corr[src], near[src])
        for s in SCENES:
            (a0, b0), (a1, b1) = rng[src][s]["now"], rng[src][s]["short"]
            p5, _, p95 = corr[src][s]["disparity_p5_p50_p95"]
            on = lambda a, b: 100 * np.mean((disp[s] >= a) & (disp[s] <= b))
            print(f"   {s:8s} {src:6s} | {p5:5.0f} {p95:5.0f} " + (f"{near[src][s]:5.0f}" if s in near[src] else "    -") +
                  f" | {a0:5.0f} .. {b0:4.0f} {(b0 - a0) * rect['to_rgb']:6.0f} | {a1:7.0f} .. {b1:4.0f} "
                  f"{(b1 - a1) * rect['to_rgb']:6.0f} | {on(a0, b0):15.1f} / {on(a1, b1):5.1f}"
                  + ("" if s in passed else "   (sign check failed: unchanged)"))
        print()
    json.dump(dict(target_percent=TARGET, far_margin=DISP_MARGIN, near_margin=near, ranges=rng),
              open(f"{OUT_DIR}/zone_ranges.json", "w"), indent=1)

    stats = {src: {s: scene_stats(rect, human[s], rgb[s], np.array(corr[src][s]["coef_rect_px"])) for s in SCENES}
             for src in SOURCES}
    masks6 = s6.load_masks("rgb")
    gts, preds, info = {}, {(src, v): {} for src in SOURCES for v in VERSIONS}, {}
    for scene in SCENES:
        others = [s for s in SCENES if s != scene]
        zone, coef = {}, {}
        for src in SOURCES:
            coef[src] = np.array(corr[src][scene]["coef_rect_px"])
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
            recs = {"human": human[scene].get(f + K, []), "auto": auto[scene].get(f + K, []) + auto[scene].get(f, [])}
            for (src, v), z in zone.items():
                w_zone, pr = np.zeros((RGB_H, RGB_W)), []
                for r in recs[src]:
                    w = z.weights(grid, [r], coef[src], True).reshape(RGB_H, RGB_W)
                    w_zone = np.maximum(w_zone, w)
                    for x, y in peaks(m, w > 0.5, N_PEAKS):
                        if m[y, x] > 0:
                            x0, y0, bw, bh = blob_box(m, x, y, r["box"][2] * optics, r["box"][3] * optics)
                            pr.append((x0, y0, bw, bh, m[y, x] / 255))
                preds[(src, v)][stem] = np.array([[x - w / 2, y - h / 2, x + w / 2, y + h / 2, c]
                                                  for x, y, w, h, c in dedupe(pr)]).reshape(-1, 5)
                cov[(src, v)] += list(w_zone[cy, cx] > 0.5)
                area[(src, v)].append(np.mean(w_zone > 0.5))
        cap.release()
        info[scene] = {k: (float(np.mean(cov[k])), float(np.mean(area[k]))) for k in zone}
        print(f"{scene} done", flush=True)

    chain = load_dir(DETECTOR_ZONES_PRED)
    out = {}
    print("\nDetector without training, now -> short zone (all labelled RGB frames)")
    print(f"{'scene':8s} {'source':6s} | {'label in zone %':>15s} | {'zone area %':>13s} | {'AP circle':>13s} | "
          f"{'with ignore':>13s} | {'AP IoU':>13s} | {'best F1':>11s}")
    for src in SOURCES:
        for scene in SCENES:
            gt = {s: b for s, b in gts.items() if s.startswith(scene + "_frame_")}
            r = {}
            for v in VERSIONS:
                pr = {s: preds[(src, v)][s] for s in gt}
                a = evaluate(pr, gt)[0]["all"]
                b = evaluate(pr, gt, IGNORE)[0]["all"]
                r[v] = dict(in_zone=info[scene][(src, v)][0], area=info[scene][(src, v)][1], ap_circle=a["ap_circle"],
                            ap_ignore=b["ap_circle"], ap_iou=a["ap_iou"], f1=a["f1_best"])
            if src == "auto":
                r["chain_ap_circle"] = evaluate({s: chain[s] for s in gt if s in chain}, gt)[0]["all"]["ap_circle"]
            out[f"{scene}/{src}"] = r
            c = lambda k, f="{:5.3f}": f"{f.format(r['now'][k])} -> {f.format(r['short'][k])}"
            print(f"{scene:8s} {src:6s} | {100 * r['now']['in_zone']:6.1f} -> {100 * r['short']['in_zone']:5.1f} | "
                  f"{100 * r['now']['area']:4.2f} -> {100 * r['short']['area']:4.2f} | {c('ap_circle')} | "
                  f"{c('ap_ignore')} | {c('ap_iou')} | {c('f1', '{:4.2f}')}", flush=True)
        m = lambda v, k: np.mean([out[f"{s}/{src}"][v][k] for s in SCENES])
        print(f"{'mean':8s} {src:6s} | {100 * m('now', 'in_zone'):6.1f} -> {100 * m('short', 'in_zone'):5.1f} | "
              f"{100 * m('now', 'area'):4.2f} -> {100 * m('short', 'area'):4.2f} | {m('now', 'ap_circle'):5.3f} -> "
              f"{m('short', 'ap_circle'):5.3f} | {m('now', 'ap_ignore'):5.3f} -> {m('short', 'ap_ignore'):5.3f} | "
              f"{m('now', 'ap_iou'):5.3f} -> {m('short', 'ap_iou'):5.3f} | {m('now', 'f1'):4.2f} -> {m('short', 'f1'):4.2f}\n")
    print("Check, auto/now against the zones/detector_zones.py predictions (AP circle): " +
          ", ".join(f"{s} {out[f'{s}/auto']['now']['ap_circle']:.3f} / {out[f'{s}/auto']['chain_ap_circle']:.3f}"
                    for s in SCENES))
    json.dump(out, open(f"{OUT_DIR}/scores.json", "w"), indent=1, default=float)

    for scene in SCENES:  # the labelled frame with most labels, human zones now (white) and short (cyan)
        f = max((f for f in rgb[scene] if rgb[scene][f]), key=lambda f: (len(rgb[scene][f]), -f))
        img = read_frame(scene, "rgb", f)
        z = Zone(rect, *sigma_from(np.concatenate([stats["human"][s][0] for s in SCENES if s != scene]),
                                   np.concatenate([stats["human"][s][1] for s in SCENES if s != scene])), optics)
        for v, col in (("now", (255, 255, 255)), ("short", (255, 255, 0))):
            z.d_lo, z.d_hi = rng["human"][scene][v]
            outline(img, rect, z, np.array(corr["human"][scene]["coef_rect_px"]), human[scene].get(f + K, []), col)
        for b in rgb[scene][f]:
            cv2.rectangle(img, (int(b[0]) - 6, int(b[1]) - 6), (int(b[0] + b[2]) + 6, int(b[1] + b[3]) + 6), (0, 0, 255), 2)
        save(f"{OUT_DIR}/{scene}_zones.jpg", cv2.resize(img, (1280, 800)),
             [f"{scene}: RGB frame {f} (labelled frame with most labels). Zone outlines (weight 0.5) of the human DVS "
              "boxes at DVS frame f-1:",
              "white = now (0.2 m .. infinity), cyan = short (own label-free range, near-end margin from the other "
              "five scenes). Red = my RGB labels (6 px larger).",
              "Image scaled from 1920 x 1200 to 1280 x 800."])

    print("label in zone = of 100 RGB labels, how many have their centre in a zone (weight > 0.5). zone area = share of "
          "the image inside a zone, mean over the labelled frames.")
    print("AP circle = average precision with the circle rule (a box is right if its centre lies in the smallest circle "
          "around the label); with ignore = the same with the zones/final_zones.py ignore regions; AP IoU = with IoU >= 0.5.")
    print("best F1 = with the best confidence cut-off of the scene itself (optimistic, the same for both zones).")
    print("human = zones from my DVS boxes (zones/final_zones.py); auto = zones from our DVS detector (zones/detector_zones.py). Only the length of "
          "the zone along the line differs between now and short.")


if __name__ == "__main__":
    main()
