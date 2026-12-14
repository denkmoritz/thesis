"""
The semi-automatic chain with zones from the tracker boxes instead of the detections;
everything else as zones/detector_zones.py.

Output: work/dataset_m3t/, results/experiments/tracking/tracker_zones/
Run: python -m thesis.experiments.tracking.tracker_zones
"""

import json
import os

import cv2
import numpy as np

from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H, load_rgb, center
from thesis.zones.rectification import load_dvs, setup
from thesis.zones.zone import Zone, raw_to_rect
from thesis.data import scene6 as s6
from thesis.common.scoring import evaluate, load_dir
from thesis.motion.motion_maps import read_frames, motion_maps, peaks
from thesis.zones.final_zones import SCENES, Z_NEAR, NEG_SHARE_MAX, DISP_MARGIN, scene_stats, sigma_from
from thesis.fused_detector.build_dataset import MIN_PEAK, MOTION_GAIN, write_labels
from thesis.zones.detector_zones import K, N_PEAKS, records, blob_box, dedupe, grid_flat
from thesis.config import PALMA_DATA, WORK

OUT = f"{WORK}/dataset_m3t"
PALMA_DIR = f"{PALMA_DATA}/insect_dataset_m3t"
OUT_DIR = "results/experiments/tracking/tracker_zones"
TRACKS = "results/tracking/choose_settings/tracks"
CUTS = "results/zones/detector_zones/auto_corrections.json"


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists -- remove it first to rebuild")
    for sub in ("A/images/all", "A/labels/all", "B2/labels/all", "folds"):
        os.makedirs(f"{OUT}/{sub}")
    os.symlink("../A/images", f"{OUT}/B2/images")
    os.makedirs(f"{OUT_DIR}/zone_motion/labels", exist_ok=True)

    corr = json.load(open(CUTS))
    auto = {s: records(np.load(f"{TRACKS}/{s}.npz")["tracks"][:, :6], 0.0) for s in SCENES}

    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    g = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    gx, gy = g[:, 0].reshape(RGB_H, RGB_W), g[:, 1].reshape(RGB_H, RGB_W)
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}

    stats = {s: scene_stats(rect, human[s], rgb[s], np.array(corr[s]["coef_rect_px"])) for s in SCENES}
    masks6 = s6.load_masks("rgb")
    stems = {s: [] for s in SCENES}
    print(f"per scene: {'frames':>6s} {'labels':>6s} {'zones':>6s} {'label in zone':>13s} {'zone area':>9s} "
          f"{'boxes B2':>8s}")
    for scene in SCENES:
        coef = np.array(corr[scene]["coef_rect_px"])
        others = [s for s in SCENES if s != scene]
        zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                      np.concatenate([stats[s][1] for s in others])), optics)
        if corr[scene]["negative_disparity_share"] > NEG_SHARE_MAX:
            p5, _, p95 = corr[scene]["disparity_p5_p50_p95"]
            zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
        else:
            zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
        cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n_lab = n_zones = n_b2 = 0
        covered, areas = [], []
        for f in sorted(f for f in rgb[scene] if rgb[scene][f]):
            stem = f"{scene}_frame_{f:06d}"
            frames = read_frames(cap, f, n_video)
            m = motion_maps(frames)["median"]
            if scene == s6.SCENE:
                for mk in masks6.values():
                    if any(q in mk["frames"] for q in range(f - 10, f + 11)):
                        m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
            recs = auto[scene].get(f + K, []) + auto[scene].get(f, [])
            w_zone = np.zeros((RGB_H, RGB_W))
            b2, preds = [], []
            for r in recs:
                w = zone.weights(grid_flat(gx, gy), [r], coef, True).reshape(RGB_H, RGB_W)
                w_zone = np.maximum(w_zone, w)
                cap_w, cap_h = r["box"][2] * optics, r["box"][3] * optics
                for i, (x, y) in enumerate(peaks(m, w > 0.5, N_PEAKS)):
                    if m[y, x] == 0:
                        continue
                    bx = blob_box(m, x, y, cap_w, cap_h)
                    preds.append((*bx, m[y, x] / 255))
                    if i == 0 and m[y, x] / 255 >= MIN_PEAK:
                        b2.append((*bx, m[y, x] / 255))
            boxes = rgb[scene][f]
            a_boxes = [(b[0] + b[2] / 2, b[1] + b[3] / 2, b[2], b[3]) for b in boxes]
            b2 = [t[:4] for t in dedupe(b2)]
            img = np.dstack([np.uint8(np.rint(w_zone * 255)),
                             np.uint8(np.clip(m.astype(np.float32) * MOTION_GAIN, 0, 255)),
                             cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)])
            cv2.imwrite(f"{OUT}/A/images/all/{stem}.png", img)
            write_labels(f"{OUT}/A/labels/all/{stem}.txt", a_boxes)
            write_labels(f"{OUT}/B2/labels/all/{stem}.txt", b2)
            with open(f"{OUT_DIR}/zone_motion/labels/{stem}.txt", "w") as fh:
                for x, y, w, h, c in dedupe(preds):
                    fh.write(f"0 {x / RGB_W:.6f} {y / RGB_H:.6f} {w / RGB_W:.6f} {h / RGB_H:.6f} {c:.6f}\n")
            for b in boxes:
                cx, cy = (int(np.clip(v, 0, lim - 1)) for v, lim in zip(center(b), (RGB_W, RGB_H)))
                covered.append(w_zone[cy, cx] > 0.5)
            areas.append(np.mean(w_zone > 0.5))
            n_lab, n_zones, n_b2 = n_lab + len(boxes), n_zones + len(recs), n_b2 + len(b2)
            stems[scene].append(stem)
        cap.release()
        print(f"   {scene:8s} {len(stems[scene]):6d} {n_lab:6d} {n_zones:6d} {np.mean(covered):13.0%} "
              f"{np.mean(areas):9.1%} {n_b2:8d}", flush=True)

    for scene in SCENES:
        train = [s for o in SCENES if o != scene for s in stems[o]]
        for lab in ("A", "B2"):
            with open(f"{OUT}/folds/{scene}_{lab}_train.txt", "w") as f:
                f.writelines(f"{PALMA_DIR}/{lab}/images/all/{s}.png\n" for s in train)
            with open(f"{OUT}/folds/{scene}_{lab}_test.txt", "w") as f:
                f.writelines(f"{PALMA_DIR}/A/images/all/{s}.png\n" for s in stems[scene])
            with open(f"{OUT}/folds/{scene}_{lab}.yaml", "w") as f:
                f.write(f"# semi-automatic chain, zones from the tracker, boxes {lab}, left-out scene {scene}\n"
                        f"train: {PALMA_DIR}/folds/{scene}_{lab}_train.txt\n"
                        f"val: {PALMA_DIR}/folds/{scene}_{lab}_test.txt\n\nnc: 1\nnames: ['insect']\n")

    gts = load_dir(f"{OUT}/A/labels/all")
    preds = load_dir(f"{OUT_DIR}/zone_motion/labels")
    print("\ndetector without training on the tracker zones (AP circle / with ignore regions / AP IoU):")
    for scene in SCENES:
        gt = {s: b for s, b in gts.items() if s.startswith(scene + "_frame_")}
        pr = {s: b for s, b in preds.items() if s in gt}
        a = evaluate(pr, gt)[0]["all"]
        b = evaluate(pr, gt, "results/zones/final_zones/ignore")[0]["all"]
        print(f"   {scene}: {a['ap_circle']:.3f} / {b['ap_circle']:.3f} / {a['ap_iou']:.3f}")
    print(f"\nwrote {OUT} ({sum(len(v) for v in stems.values())} images) and {OUT_DIR}/")


if __name__ == "__main__":
    main()
