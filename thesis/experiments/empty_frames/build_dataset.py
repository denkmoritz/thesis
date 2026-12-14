"""
Test frames without insects for the fused RGB detector: N_EMPTY frames per scene with no DVS
annotation within GAP frames, built as for training with zone channel 0 (zero) or YOLOv8l zones (v8l).

Output: work/dataset_empty/, results/experiments/empty_frames/build_dataset/frames.json
Run: python -m thesis.experiments.empty_frames.build_dataset
"""

import csv
import json
import os

import cv2
import numpy as np

from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H, load_rgb
from thesis.zones.rectification import load_dvs, setup
from thesis.zones import row_offset as s4
from thesis.zones.zone import Zone, raw_to_rect
from thesis.data import scene6 as s6
from thesis.motion.motion_maps import read_frames, motion_maps
from thesis.zones.final_zones import SCENES, Z_NEAR, NEG_SHARE_MAX, DISP_MARGIN, scene_stats, sigma_from
from thesis.fused_detector.build_dataset import MOTION_GAIN, write_labels
from thesis.zones.detector_zones import records, grid_flat
from thesis.config import PALMA_DATA, WORK

OUT = f"{WORK}/dataset_empty"
PALMA_DIR = f"{PALMA_DATA}/insect_dataset_empty"
OUT_DIR = "results/experiments/empty_frames/build_dataset"
DET = "results/runs/dvs_ultra/frames/dvs_yolov8l_{s}_s0.npz"
CHAIN = "results/zones/detector_zones_yolov8l/auto_corrections.json"
N_EMPTY = 100  # per scene
GAP = 50  # frames without any DVS annotation before and after
EDGE = 10  # full motion window f-10 .. f+10 inside the video
K = s4.K


def annotated_frames(scene):
    with open(f"{DATA_DIR}/{scene}_annotation.csv", newline="") as f:
        return {int(r["frame_index"]) for r in csv.DictReader(f)}


def pick_frames(scene, n_video):
    ann = np.array(sorted(annotated_frames(scene)))
    cand = np.arange(EDGE, n_video - EDGE - 1)
    # distance of every candidate to the nearest annotated frame
    i = np.clip(np.searchsorted(ann, cand), 1, len(ann) - 1)
    dist = np.minimum(np.abs(cand - ann[i - 1]), np.abs(cand - ann[i]))
    free = cand[dist > GAP]
    if len(free) <= N_EMPTY:
        return [int(f) for f in free]
    return [int(free[j]) for j in np.unique(np.linspace(0, len(free) - 1, N_EMPTY).round().astype(int))]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists -- remove it first to rebuild")
    for kind in ("zero", "v8l"):
        for sub in ("images/all", "labels/all"):
            os.makedirs(f"{OUT}/{kind}/{sub}")
    os.makedirs(f"{OUT}/folds")
    os.makedirs(OUT_DIR, exist_ok=True)

    chain = json.load(open(CHAIN))
    rect = setup()
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    g = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    gx, gy = g[:, 0].reshape(RGB_H, RGB_W), g[:, 1].reshape(RGB_H, RGB_W)
    human = {s: load_dvs(s) for s in SCENES}
    rgb = {s: load_rgb(s) for s in SCENES}
    # zone width per scene as in zones/detector_zones.py: sigma from the five other scenes, with the scene's own correction
    stats = {s: scene_stats(rect, human[s], rgb[s], np.array(chain[s]["coef_rect_px"])) for s in SCENES}
    masks6 = s6.load_masks("rgb")

    summary = {}
    print(f"{'scene':8s} {'picked':>6s} {'with v8l zone':>13s} {'zone area':>9s}")
    for scene in SCENES:
        coef = np.array(chain[scene]["coef_rect_px"])
        others = [s for s in SCENES if s != scene]
        zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                      np.concatenate([stats[s][1] for s in others])), optics)
        if chain[scene]["negative_disparity_share"] > NEG_SHARE_MAX:
            p5, _, p95 = chain[scene]["disparity_p5_p50_p95"]
            zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
        else:
            zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
        auto = records(np.load(DET.format(s=scene))["det"], chain[scene]["confidence_cutoff"])

        cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = pick_frames(scene, n_video)
        rows, areas = [], []
        for f in frames:
            stem = f"{scene}_frame_{f:06d}"
            fr = read_frames(cap, f, n_video)
            m = motion_maps(fr)["median"]
            if scene == s6.SCENE:
                for mk in masks6.values():
                    if any(q in mk["frames"] for q in range(f - 10, f + 11)):
                        m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
            recs = auto.get(f + K, []) + auto.get(f, [])
            w_zone = np.zeros((RGB_H, RGB_W))
            for r in recs:
                w_zone = np.maximum(w_zone, zone.weights(grid_flat(gx, gy), [r], coef, True).reshape(RGB_H, RGB_W))
            green = np.uint8(np.clip(m.astype(np.float32) * MOTION_GAIN, 0, 255))
            red = cv2.cvtColor(fr[0], cv2.COLOR_BGR2GRAY)
            cv2.imwrite(f"{OUT}/zero/images/all/{stem}.png", np.dstack([np.zeros_like(red), green, red]))
            cv2.imwrite(f"{OUT}/v8l/images/all/{stem}.png",
                        np.dstack([np.uint8(np.rint(w_zone * 255)), green, red]))
            for kind in ("zero", "v8l"):
                write_labels(f"{OUT}/{kind}/labels/all/{stem}.txt", [])
            rows.append(dict(frame=f, dvs_detections=len(recs), zone_area=float(np.mean(w_zone > 0.5))))
            areas.append(np.mean(w_zone > 0.5))
        cap.release()
        summary[scene] = rows
        for kind in ("zero", "v8l"):
            stems = [f"{scene}_frame_{r['frame']:06d}" for r in rows]
            with open(f"{OUT}/folds/{scene}_{kind}_test.txt", "w") as fh:
                fh.writelines(f"{PALMA_DIR}/{kind}/images/all/{s}.png\n" for s in stems)
            with open(f"{OUT}/folds/{scene}_{kind}.yaml", "w") as fh:
                fh.write(f"# experiments/empty_frames/build_dataset.py: frames without insects, zone channel '{kind}', scene {scene}\n"
                         f"train: {PALMA_DIR}/folds/{scene}_{kind}_test.txt\n"
                         f"val: {PALMA_DIR}/folds/{scene}_{kind}_test.txt\n\nnc: 1\nnames: ['insect']\n")
        with_zone = np.mean([r["dvs_detections"] > 0 for r in rows])
        print(f"{scene:8s} {len(rows):6d} {with_zone:13.0%} {np.mean(areas):9.2%}", flush=True)
    with open(f"{OUT_DIR}/frames.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nwrote {OUT} and {OUT_DIR}/frames.json")


if __name__ == "__main__":
    main()
