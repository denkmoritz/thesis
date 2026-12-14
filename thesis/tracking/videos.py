"""
Tracking videos: DVS and RGB video per scene with one coloured, numbered box per track.

Solid box = detection, dashed box = predicted or filled-in box.

Output: results/tracking/videos/full/ and clips/
Run: python -m thesis.tracking.videos [scene ...] [--tracker carried|rgb|fused] [--only full|clip] [--clip A B] [--preview F]
"""

import argparse
import json
import os
import subprocess
from collections import defaultdict

import cv2
import numpy as np

from thesis.tracking import joining as s25
from thesis.tracking import rgb_tracking as s26c
from thesis.tracking import videos_side_by_side as s30
from thesis.data.dataset import DATA_DIR
from thesis.zones.final_zones import SCENES
from thesis.tracking.tracker import CUTS
from thesis.tracking.reference_ids import OUT_DIR as GT_DIR
from thesis.tracking.rgb_reference_ids import zones

OUT_DIR = "results/tracking/videos"
REAL_FPS = 100
FULL_SPEED = 0.5
CLIP_SPEED = 0.25
CLIP_S = 5.0  # seconds of real time per clip
TAIL = 30  # frames of trail behind each box (0.3 s), fading out
FADE = (0.25, 0.55, 1.0)  # opacity of the oldest, middle and newest third of the trail
STYLE = {  # per image: box margin px, line width, label font size
    "dvs": dict(margin=6, thick=2, font=0.5),
    "rgb": dict(margin=10, thick=3, font=0.7),
}
SIZE = {"dvs": (1280, 720), "rgb": (1920, 1200)}
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
# Color-blind safe Paul Tol "bright", as in the figures (plotting/thesis.mplstyle), grey left out
# (too close to the background); cycled by ID, so the number on the label tells IDs apart once colors repeat.
TOL = ["4477AA", "EE6677", "228833", "CCBB44", "66CCEE", "AA3377"]


def colour(i):
    h = TOL[(int(i) - 1) % len(TOL)]
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)  # BGR


def renumber(rows, mapping=None):
    """Track IDs (column 6) -> 1, 2, 3 ... in order of first frame (or by a given mapping)."""
    if mapping is None:
        first = {}
        for f, i in sorted(zip(rows[:, 0].astype(int), rows[:, 6].astype(int))):
            first.setdefault(i, f)
        mapping = {i: k + 1 for k, i in enumerate(sorted(first, key=lambda i: (first[i], i)))}
    out = rows.copy()
    out[:, 6] = [mapping.get(int(i), -1) for i in rows[:, 6]]
    return out[out[:, 6] > 0], mapping


def label(img, s, x, y, col, size):
    """ID in a small filled box, its lower-left corner at (x, y)."""
    (w, h), base = cv2.getTextSize(s, FONT, size, 1)
    y = max(y, h + base + 2)
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y), col, -1)
    dark = sum(col) > 380  # light colour -> black text
    cv2.putText(img, s, (x + 2, y - base), FONT, size, BLACK if dark else WHITE, 1, cv2.LINE_AA)


def by_frame(rows):
    """frame -> [(id, x1, y1, x2, y2, detected)]; id -> {frame: centre}. Column 7 = detected (1) or not (0)."""
    boxes, paths = defaultdict(list), defaultdict(dict)
    for r in rows:
        f, i = int(r[0]), int(r[6])
        boxes[f].append((i, *r[1:5], int(r[7])))
        paths[i][f] = ((r[1] + r[3]) / 2, (r[2] + r[4]) / 2)
    return boxes, paths


def detected_flag(rows, det):
    """Column 7 for saved rgb / fused tracks (saved without it): 1 where the track box is a detection box of
    that frame (the tracker copies the detection box; predicted and filled-in boxes are not detections)."""
    by_f = defaultdict(list)
    for d in det:
        by_f[int(d[0])].append(d[1:5])
    flag = [int(any(np.abs(np.asarray(b) - r[1:5]).max() < 0.01 for b in by_f.get(int(r[0]), []))) for r in rows]
    return np.c_[rows[:, :7], flag]


def dashed_rect(img, p1, p2, col, thick, dash=6):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash))
        for k in range(0, n, 2):
            s0, s1 = k / n, min(1.0, (k + 1) / n)
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * s0), int(a[1] + (b[1] - a[1]) * s0)),
                     (int(a[0] + (b[0] - a[0]) * s1), int(a[1] + (b[1] - a[1]) * s1)), col, thick, cv2.LINE_AA)


def draw(img, f, boxes, paths, st):
    trails = [img.copy() for _ in FADE]
    for i, *_ in boxes.get(f, []):
        pts = [paths[i][g] for g in range(f - TAIL, f + 1) if g in paths[i]]
        if len(pts) < 2:
            continue
        pts = np.int32(np.round(pts))
        for k, layer in enumerate(trails):
            seg = pts[k * len(pts) // len(FADE): (k + 1) * len(pts) // len(FADE) + 1]
            if len(seg) > 1:
                cv2.polylines(layer, [seg], False, colour(i), st["thick"], cv2.LINE_AA)
    for layer, a in zip(trails, FADE):
        cv2.addWeighted(layer, a, img, 1 - a, 0, img)
    m = st["margin"]
    for i, x1, y1, x2, y2, det in boxes.get(f, []):
        p1 = (int(round(x1)) - m, int(round(y1)) - m)
        p2 = (int(round(x2)) + m, int(round(y2)) + m)
        if det:  # box of a detection: solid
            cv2.rectangle(img, p1, p2, colour(i), st["thick"], cv2.LINE_AA)
        else:  # predicted by the tracker or filled in by joining: dashed, thinner
            dashed_rect(img, p1, p2, colour(i), max(1, st["thick"] - 1))
        label(img, str(i), p1[0], p1[1] - 1, colour(i), st["font"])


def corner(img, s, size):
    (w, h), base = cv2.getTextSize(s, FONT, size, 1)
    H = img.shape[0]
    roi = img[H - h - base - 16:H, :w + 20]
    roi[:] = (roi * 0.4).astype(np.uint8)
    cv2.putText(img, s, (10, H - base - 8), FONT, size, WHITE, 1, cv2.LINE_AA)


class Writer:
    def __init__(self, path, size, fps):
        self.path = path
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
             "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(img.tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print(f"wrote {self.path}", flush=True)


def best_window(n, rows_list, length):
    """Start frame of the window of `length` frames with the most track boxes."""
    per = np.zeros(n)
    for rows in rows_list:
        f = rows[:, 0].astype(int)
        np.add.at(per, f[(f >= 0) & (f < n)], 1)
    s = np.convolve(per, np.ones(length), "valid")
    return int(np.argmax(s))


def render(scene, frames, data, writers, tracker, preview=False):
    cap = {m: cv2.VideoCapture(f"{DATA_DIR}/{scene}_{m}.mp4") for m in SIZE}
    for c in cap.values():
        c.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    for k, f in enumerate(frames):
        imgs = {}
        for m, c in cap.items():
            ok, img = c.read()
            if not ok:
                return
            boxes, paths = data[m]
            draw(img, f, boxes, paths, STYLE[m])
            name = "DVS" if m == "dvs" else f"RGB, {tracker}"  # which method, on every frame
            corner(img, f"Scene {scene[0]}   {name}   t = {f / REAL_FPS:.2f} s", STYLE[m]["font"] + 0.1)
            imgs[m] = img
        if preview:
            for m, img in imgs.items():
                p = f"{OUT_DIR}/{scene}_{m}_preview_{f:06d}.jpg"
                cv2.imwrite(p, img)
                print(f"wrote {p}")
            return
        for m, w in writers.items():
            w.write(imgs[m])
        if k % 3000 == 0:
            print(f"   {scene} {k}/{len(frames)}", flush=True)


def scene_videos(scene, tracker, only, clip, preview, zs, rect, settings):
    dvs_rows, mapping = renumber(np.load(f"{s25.OUT_DIR}/tracks/{scene}.npz")["tracks"])
    if tracker == "carried":
        carried = s30.carried_all(scene, zs, rect, settings)
        rgb_rows, _ = renumber(np.c_[carried[:, :7], np.ones(len(carried))], mapping)  # every carried box is a detection
    else:
        det = np.load(f"{s26c.ALL}/{scene}_{'nozone' if tracker == 'rgb' else 'fused'}.npz")["det"]
        rgb_rows, _ = renumber(detected_flag(np.load(f"{s26c.OUT_DIR}/tracks/{scene}_{tracker}.npz")["tracks"], det))
    data = {"dvs": by_frame(dvs_rows), "rgb": by_frame(rgb_rows)}
    n_gt = len(np.unique(np.load(f"{GT_DIR}/ids/{scene}.npz")["ids"][:, 5]))

    caps = [cv2.VideoCapture(f"{DATA_DIR}/{scene}_{m}.mp4") for m in SIZE]
    n = int(min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps))
    length = int(CLIP_S * REAL_FPS)
    a = clip[0] if clip else best_window(n, [dvs_rows], length)  # DVS only: same window for every tracker
    b = clip[1] if clip else a + length - 1
    print(f"{scene}: {len(np.unique(dvs_rows[:, 6]))} DVS tracks, {len(np.unique(rgb_rows[:, 6]))} {tracker} "
          f"tracks, {n_gt} labelled insects; {n} frames ({n / REAL_FPS:.1f} s); clip frames {a}-{b} "
          f"(t = {a / REAL_FPS:.2f}-{b / REAL_FPS:.2f} s)", flush=True)

    if preview is not None:
        os.makedirs(OUT_DIR, exist_ok=True)
        render(scene, [preview], data, {}, tracker, preview=True)
        return
    suffix = f"_{tracker}"  # always named, also for carried
    if only in (None, "full"):
        os.makedirs(f"{OUT_DIR}/full", exist_ok=True)
        w = {m: Writer(f"{OUT_DIR}/full/{scene}_{m}{suffix if m == 'rgb' else ''}_{FULL_SPEED:g}x.mp4", SIZE[m],
                       FULL_SPEED * REAL_FPS) for m in SIZE}
        render(scene, list(range(n)), data, w, tracker)
        for x in w.values():
            x.close()
    if only in (None, "clip"):
        os.makedirs(f"{OUT_DIR}/clips", exist_ok=True)
        win = lambda r: r[(r[:, 0] >= a) & (r[:, 0] <= b)]  # clip: numbers start at 1 inside the clip
        d_c, m_c = renumber(win(dvs_rows))
        if tracker == "carried":
            rest = sorted(set(win(rgb_rows)[:, 6].astype(int)) - set(m_c))
            r_c, _ = renumber(win(rgb_rows), {**m_c, **{i: len(m_c) + k + 1 for k, i in enumerate(rest)}})
        else:
            r_c, _ = renumber(win(rgb_rows))
        data_c = {"dvs": by_frame(d_c), "rgb": by_frame(r_c)}
        w = {m: Writer(f"{OUT_DIR}/clips/{scene}_{m}{suffix if m == 'rgb' else ''}_{a}-{b}_{CLIP_SPEED:g}x.mp4",
                       SIZE[m], CLIP_SPEED * REAL_FPS) for m in SIZE}
        render(scene, list(range(a, min(b + 1, n))), data_c, w, tracker)
        for x in w.values():
            x.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*", default=SCENES)
    ap.add_argument("--tracker", choices=("carried", "rgb", "fused"), default="carried")
    ap.add_argument("--only", choices=("full", "clip"))
    ap.add_argument("--clip", type=int, nargs=2)
    ap.add_argument("--preview", type=int)
    a = ap.parse_args()
    zs, rect, _ = zones(json.load(open(CUTS)))
    settings = json.load(open(f"{s26c.OUT_DIR}/settings.json"))
    for s in a.scenes:
        scene_videos(s, a.tracker, a.only, a.clip, a.preview, zs, rect, settings)


if __name__ == "__main__":
    main()
