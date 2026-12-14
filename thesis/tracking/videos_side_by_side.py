"""
Side-by-side video per scene: DVS tracks left, RGB tracks right (replaced by tracking/videos.py).

Output: results/tracking/videos_side_by_side/<scene>_<tracker>.mp4
Run: python -m thesis.tracking.videos_side_by_side [scene ...] [--tracker carried|rgb|fused] [--active] [--preview F]
"""

import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from thesis.tracking import joining as s25
from thesis.tracking import rgb_tracking as s26c
from thesis.data.dataset import DATA_DIR
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS
from thesis.tracking.reference_ids import colour
from thesis.tracking.rgb_reference_ids import zones

OUT_DIR = "results/tracking/videos_side_by_side"
RGB_W, RGB_H, DVS_W, DVS_H = 1920, 1200, 1280, 720
MAX_WIDTH = 3840
GAP = 12
TAIL = 50  # frames of path behind each box (0.5 s at 100 fps)
PAD = 50  # --active: frames kept before / after a track
MARGIN = {"dvs": 6, "rgb": 10}  # px (in that image) the drawn box is larger than the track box
WHITE = (255, 255, 255)


def carried_all(scene, zs, rect, settings):
    """Carried tracks on every frame where a DVS track is near (cached)."""
    path = f"{OUT_DIR}/carried/{scene}.npz"
    if os.path.exists(path):
        return np.load(path)["tracks"]
    dvs = np.load(f"{s25.OUT_DIR}/tracks/{scene}.npz")["tracks"]
    det = np.load(f"{s26c.ALL}/{scene}_fused.npz")["det"]
    frames = sorted({int(f) - k for f in dvs[:, 0] for k in (K, 0)})
    frames = [f for f in frames if f >= 0]
    zone, coef = zs[scene]
    out = s26c.carry(dvs, det, settings["carried"][scene]["detector_cut_a"], rect, zone, coef, frames)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, tracks=out)
    return out


def by_frame(rows, id_col):
    """frame -> list of (id, x1, y1, x2, y2); id -> {frame: centre}."""
    boxes, paths = defaultdict(list), defaultdict(dict)
    for r in rows:
        f, i = int(r[0]), int(r[id_col])
        boxes[f].append((i, *r[1:5]))
        paths[i][f] = ((r[1] + r[3]) / 2, (r[2] + r[4]) / 2)
    return boxes, paths


def draw(img, f, boxes, paths, scale, margin, thick):
    for i, x1, y1, x2, y2 in boxes.get(f, []):
        col = colour(i)
        pts = [paths[i][g] for g in range(f - TAIL, f + 1) if g in paths[i]]
        if len(pts) > 1:
            cv2.polylines(img, [np.int32(np.round(np.array(pts) * scale))], False, col, max(1, thick - 1), cv2.LINE_AA)
        p1 = (int(round(x1 * scale)) - margin, int(round(y1 * scale)) - margin)
        p2 = (int(round(x2 * scale)) + margin, int(round(y2 * scale)) + margin)
        cv2.rectangle(img, p1, p2, col, thick, cv2.LINE_AA)
        for c, t in (((0, 0, 0), thick + 3), (col, thick)):
            cv2.putText(img, str(i), (p2[0] + 6, p1[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, t, cv2.LINE_AA)


def text(img, s, org, size=1.1):
    for c, t in (((0, 0, 0), 5), (WHITE, 2)):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, c, t, cv2.LINE_AA)


def frames_to_show(n, active_frames, active):
    if not active:
        return list(range(n))
    keep = np.zeros(n, bool)
    for f in active_frames:
        keep[max(0, f - PAD):min(n, f + PAD + 1)] = True
    return np.flatnonzero(keep).tolist()


def video(scene, tracker, active, preview, zs, rect, settings):
    dvs_rows = np.load(f"{s25.OUT_DIR}/tracks/{scene}.npz")["tracks"]
    rgb_rows = (carried_all(scene, zs, rect, settings) if tracker == "carried"
                else np.load(f"{s26c.OUT_DIR}/tracks/{scene}_{tracker}.npz")["tracks"])
    d_boxes, d_paths = by_frame(dvs_rows, 6)
    r_boxes, r_paths = by_frame(rgb_rows, 6)

    s_dvs = RGB_H / DVS_H  # DVS shown at the RGB height
    dvs_w = int(round(DVS_W * s_dvs))
    width = dvs_w + GAP + RGB_W
    fit = min(1.0, MAX_WIDTH / width)
    out_w, out_h = int(width * fit) // 2 * 2, int(RGB_H * fit) // 2 * 2

    cap_d = cv2.VideoCapture(f"{DATA_DIR}/{scene}_dvs.mp4")
    cap_r = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
    n = int(min(cap_d.get(cv2.CAP_PROP_FRAME_COUNT), cap_r.get(cv2.CAP_PROP_FRAME_COUNT)))
    show = [preview] if preview is not None else frames_to_show(n, set(d_boxes) | set(r_boxes), active)
    right = ("carried DVS tracks (same ID = same insect as left)" if tracker == "carried"
             else f"{tracker} tracker (IDs unrelated to the left)")
    print(f"{scene}: {len(np.unique(dvs_rows[:, 6]))} DVS tracks, {len(np.unique(rgb_rows[:, 6]))} {tracker} tracks; "
          f"{len(show)} of {n} frames, video {out_w}x{out_h}", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/{scene}_{tracker}{'_active' if active else ''}.mp4"
    writer = None
    if preview is None:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), 100, (out_w, out_h))
        if not writer.isOpened():
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 100, (out_w, out_h))
        assert writer.isOpened(), path

    pos = -1
    for k, f in enumerate(show):
        if f != pos + 1:  # jump (--active / preview): seek, otherwise read on
            cap_d.set(cv2.CAP_PROP_POS_FRAMES, f)
            cap_r.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok_d, dvs = cap_d.read()
        ok_r, rgb = cap_r.read()
        if not (ok_d and ok_r):
            break
        pos = f
        dvs = cv2.resize(dvs, (dvs_w, RGB_H), interpolation=cv2.INTER_LINEAR)
        draw(dvs, f, d_boxes, d_paths, s_dvs, int(round(MARGIN["dvs"] * s_dvs)), 3)
        draw(rgb, f, r_boxes, r_paths, 1.0, MARGIN["rgb"], 3)
        canvas = np.hstack([dvs, np.full((RGB_H, GAP, 3), 40, np.uint8), rgb])
        small = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
        text(small, f"{scene}  frame {f}  t = {f / 100:.2f} s", (20, 44))
        text(small, "DVS: tracking/joining.py tracks", (20, out_h - 24), 0.9)
        text(small, f"RGB: {right}", (int((dvs_w + GAP) * fit) + 20, out_h - 24), 0.9)
        if preview is not None:
            out = f"{OUT_DIR}/{scene}_{tracker}_preview_{f:06d}.jpg"
            cv2.imwrite(out, small)
            print(f"wrote {out}")
            return
        writer.write(small)
        if k % 2000 == 0:
            print(f"   {scene} {k}/{len(show)}", flush=True)
    writer.release()
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*", default=SCENES)
    ap.add_argument("--tracker", choices=("carried", "rgb", "fused"), default="carried")
    ap.add_argument("--active", action="store_true")
    ap.add_argument("--preview", type=int)
    a = ap.parse_args()
    zs, rect, _ = zones(json.load(open(CUTS)))
    settings = json.load(open(f"{s26c.OUT_DIR}/settings.json"))
    for s in a.scenes:
        video(s, a.tracker, a.active, a.preview, zs, rect, settings)


if __name__ == "__main__":
    main()
