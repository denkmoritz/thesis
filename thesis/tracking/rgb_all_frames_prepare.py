"""
Pack the zone data for the PALMA run of tracking/rgb_all_frames.py and check that it
rebuilds the training images exactly.

Output: results/tracking/rgb_all_frames/palma/<scene>_zone.npz, grid.npz
Run: python -m thesis.tracking.rgb_all_frames_prepare
"""

import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from thesis.tracking import rgb_all_frames as raf
from thesis.data import scene6 as s6
from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H
from thesis.zones.rectification import rect_dvs
from thesis.zones.zone import raw_to_rect
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import detections, records
from thesis.tracking.tracker import CUTS
from thesis.tracking.rgb_reference_ids import zones
from thesis.config import WORK

OUT_DIR = "results/tracking/rgb_all_frames/palma"
PNG = {"fused": f"{WORK}/dataset_m3d/A/images/all", "nozone": f"{WORK}/dataset_m3/nozone/images/all"}


def pack():
    os.makedirs(OUT_DIR, exist_ok=True)
    cuts = json.load(open(CUTS))
    zs, rect, _ = zones(cuts)
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    g = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])
    np.savez(f"{OUT_DIR}/grid.npz", gx=g[:, 0].reshape(RGB_H, RGB_W), gy=g[:, 1].reshape(RGB_H, RGB_W))
    for scene in SCENES:
        zone, coef = zs[scene]
        recs = records(detections(scene)[0], cuts[scene]["confidence_cutoff"])
        frame, xd, yd, h = [], [], [], []
        for f in sorted(recs):
            for r, (x, y) in zip(recs[f], rect_dvs(rect, [r["c"] for r in recs[f]])):
                frame.append(f), xd.append(x), yd.append(y), h.append(r["box"][3])
        cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        extra = {}
        if scene == s6.SCENE:
            extra["masks"] = json.dumps([dict(m, frames=sorted(m["frames"])) for m in s6.load_masks("rgb").values()])
        np.savez(f"{OUT_DIR}/{scene}_zone.npz", sigma_rows=zone.sigma_rows, sigma_vals=zone.sigma_vals, coef=coef,
                 to_rgb=zone.to_rgb, h_scale=zone.h_scale, d_lo=zone.d_lo, d_hi=zone.d_hi, rec_frame=np.array(frame),
                 rec_xd=np.array(xd, np.float32), rec_yd=np.array(yd, np.float32), rec_h=np.array(h),
                 n_video=n_video, **extra)
        print(f"   {scene}: {len(frame)} DVS records, {n_video} video frames", flush=True)


def check_scene(scene):
    p = raf.Pack(OUT_DIR, scene)
    frames = sorted(int(n[-10:-4]) for n in os.listdir(PNG["fused"]) if n.startswith(scene + "_frame_"))
    diff = {k: np.zeros(3) for k in PNG}
    worst = {k: 0 for k in PNG}
    n = 0
    for f, fr in raf.frames_around(f"{DATA_DIR}/{scene}_rgb.mp4", frames, p.n_video):
        for k, with_zone in (("fused", True), ("nozone", False)):
            a = raf.build(p, f, fr, with_zone).astype(int)
            b = cv2.imread(f"{PNG[k]}/{scene}_frame_{f:06d}.png").astype(int)
            diff[k] += (a != b).reshape(-1, 3).sum(0)
            worst[k] = max(worst[k], int(np.abs(a - b).max()))
        n += RGB_W * RGB_H
    return scene, len(frames), diff, worst, n


def main():
    print("1. pack for PALMA")
    pack()
    print("\n2. rebuilt images of the labelled frames vs training PNGs (share of pixels that differ, largest difference)")
    with Pool(6) as pool:
        for scene, nf, diff, worst, n in pool.imap(check_scene, SCENES):
            print(f"   {scene}: {nf} frames | " + " | ".join(
                f"{k}: zone {100 * d[0] / n:.4f} %, motion {100 * d[1] / n:.4f} %, grey {100 * d[2] / n:.4f} %, "
                f"max {worst[k]}" for k, d in diff.items()), flush=True)


if __name__ == "__main__":
    main()
