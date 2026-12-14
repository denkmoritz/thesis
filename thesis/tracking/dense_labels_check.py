"""
Check the dense RGB labels of one clip (CVAT for video 1.1, labels/dense/<clip>/annotations.xml).

Checks the frame offset, old vs dense labels, per-track statistics, and dense tracks vs the
DVS reference IDs; writes images of DVS insects that rarely got a dense box.

Output: results/tracking/dense_labels_check/
Run: python -m thesis.tracking.dense_labels_check 6_h-h-h_1700-2199
"""

import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import numpy as np

from thesis.data.dataset import RGB_W, RGB_H, load_rgb
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS, save
from thesis.tracking.reference_ids import colour
from thesis.tracking.rgb_reference_ids import assign, outline, reference_records, zones
from thesis.zones.zone import raw_to_rect
from thesis.config import DENSE_LABELS

OUT_DIR = "results/tracking/dense_labels_check"
DENSE_DIR = f"{DENSE_LABELS}"
CROP_W, CROP_H, ZOOM = 320, 200, 3


def read_cvat(path, first):
    """rows (n, 8) = video frame, x1, y1, x2, y2, track, keyframe, uncertain (visible boxes only); outside rows."""
    rows, outside = [], []
    for t in ET.parse(path).getroot().findall("track"):
        for b in t.findall("box"):
            unc = b.find("attribute[@name='uncertain']")
            r = [int(b.get("frame")) + first, *(float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")),
                 int(t.get("id")), b.get("keyframe") == "1", unc is not None and unc.text == "true"]
            (outside if b.get("outside") == "1" else rows).append(r)
    return np.array(rows, float).reshape(-1, 8), np.array(outside, float).reshape(-1, 8)


def centres(b):
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def old_vs_dense(old, rows, offset):
    """Per old label: centre distance to the nearest dense box (frame + offset), inside the circle?, size ratio."""
    out = []
    for f, boxes in old.items():
        d = rows[rows[:, 0] == f + offset, 1:5]
        for x, y, w, h in boxes:
            if not len(d):
                out.append((np.inf, False, np.nan))
                continue
            dist = np.hypot(*(centres(d) - (x + w / 2, y + h / 2)).T)
            i = int(dist.argmin())
            size = np.sqrt((d[i, 2] - d[i, 0]) * (d[i, 3] - d[i, 1])) / np.sqrt(w * h)
            out.append((dist[i], dist[i] <= np.hypot(w, h) / 2, size))
    return np.array(out).reshape(-1, 3)


def stretches(frames):
    cut = np.nonzero(np.diff(frames) > 1)[0]
    return [(int(a), int(b)) for a, b in zip(np.r_[frames[0], frames[cut + 1]], np.r_[frames[cut], frames[-1]])]


def missing_image(path, clip_dir, first, f_list, ins, rows, rect, zone, coef, recs_all, caption):
    panels = []
    for f in f_list:
        img = cv2.imread(f"{clip_dir}/helper/frame_{f:06d}.jpg")
        recs = recs_all.get(f + K, {}).get(ins, []) + recs_all.get(f, {}).get(ins, [])
        outline(img, rect, zone, coef, recs, (0, 255, 255))
        # crop centre: strongest green (motion) inside this insect's zone, else the zone's middle
        g = img[..., 1].astype(int) - np.maximum(img[..., 0], img[..., 2]).astype(int)
        sy, sx = np.mgrid[0:RGB_H:4, 0:RGB_W:4]
        w = zone.weights(raw_to_rect(rect, np.c_[sx.ravel(), sy.ravel()]), recs, coef, True).reshape(sx.shape)
        score = np.where(w > 0.5, g[::4, ::4], -999)
        iy, ix = np.unravel_index(score.argmax(), score.shape) if (w > 0.5).any() else (sy.shape[0] // 2, sy.shape[1] // 2)
        cx, cy = int(sx[iy, ix]), int(sy[iy, ix])
        for r in rows[rows[:, 0] == f]:
            col = colour(int(r[5]))
            cv2.rectangle(img, (int(r[1]) - 4, int(r[2]) - 4), (int(r[3]) + 4, int(r[4]) + 4), col, 2)
            cv2.putText(img, f"#{int(r[5])}", (int(r[3]) + 6, int(r[2])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        x0 = int(np.clip(cx - CROP_W // 2, 0, RGB_W - CROP_W))
        y0 = int(np.clip(cy - CROP_H // 2, 0, RGB_H - CROP_H))
        crop = cv2.resize(img[y0:y0 + CROP_H, x0:x0 + CROP_W], (CROP_W * ZOOM, CROP_H * ZOOM),
                          interpolation=cv2.INTER_NEAREST)
        full = img.copy()
        cv2.rectangle(full, (x0, y0), (x0 + CROP_W, y0 + CROP_H), (255, 255, 255), 3)
        full = cv2.resize(full, (CROP_H * ZOOM * RGB_W // RGB_H, CROP_H * ZOOM))
        cv2.putText(full, f"video frame {f} (CVAT {f - first})",
                    (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(np.hstack([full, crop]))
    save(path, np.vstack(panels), caption)


def main():
    clip = sys.argv[1]
    scene, rng = clip.rsplit("_", 1)
    first, last = map(int, rng.split("-"))
    clip_dir = f"{DENSE_DIR}/{clip}"
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, outside = read_cvat(f"{clip_dir}/annotations.xml", first)
    old_all = load_rgb(scene)
    old = {f: b for f, b in old_all.items() if first <= f <= last and b}
    print(f"{clip}: {len(np.unique(rows[:, 5]))} dense tracks, {len(rows)} visible boxes on "
          f"{len(np.unique(rows[:, 0]))} of {last - first + 1} frames; {int(rows[:, 6].sum())} keyframes, "
          f"{int(rows[:, 7].sum())} uncertain boxes")

    print("\n1. Frame offset, checked on the earlier labelled frames in the clip "
          f"({len(old)} frames, {sum(len(b) for b in old.values())} labels): mean centre distance (px)")
    offs = {o: old_vs_dense(old, rows, o) for o in range(-3, 4)}
    mean = {o: float(np.mean(np.minimum(v[:, 0], 200))) for o, v in offs.items()}
    print("   " + ", ".join(f"{o:+d}: {m:.1f}" for o, m in mean.items()))
    best = min(mean, key=mean.get)
    print(f"   best offset {best:+d} (0 = CVAT frame k is video frame {first} + k, as expected)")

    v = offs[best]
    print("\n2. Earlier labels vs dense boxes on the same frames")
    print(f"   {int(v[:, 1].sum())} of {len(v)} earlier labels have a dense box (centre inside the circle); centre "
          f"distance median {np.median(v[:, 0]):.1f} px; size dense / earlier median {np.nanmedian(v[:, 2]):.2f} "
          f"(range {np.nanmin(v[:, 2]):.2f}-{np.nanmax(v[:, 2]):.2f})")

    print("\n3. Dense tracks")
    print(f"   {'track':>5s} {'frames':>11s} {'visible':>7s} {'keyfr.':>6s} {'uncert.':>7s} {'size px':>7s} "
          f"{'largest step':>12s}  visible stretches (video frames)")
    tracks = {}
    for t in np.unique(rows[:, 5]).astype(int).tolist():
        r = rows[rows[:, 5] == t]
        r = r[np.argsort(r[:, 0])]
        c = centres(r[:, 1:5])
        size = np.sqrt((r[:, 3] - r[:, 1]) * (r[:, 4] - r[:, 2]))
        nxt = np.diff(r[:, 0]) == 1
        step = np.hypot(*np.diff(c, axis=0).T)[nxt] / size[:-1][nxt] if nxt.any() else np.zeros(1)
        st = stretches(r[:, 0].astype(int))
        tracks[t] = dict(first=int(r[0, 0]), last=int(r[-1, 0]), visible=len(r), keyframes=int(r[:, 6].sum()),
                         uncertain=int(r[:, 7].sum()), size=float(np.median(size)), size_max=float(size.max()),
                         step_max=float(step.max()), stretches=st)
        print(f"   {t:5d} {int(r[0, 0]):5d}-{int(r[-1, 0]):5d} {len(r):7d} {int(r[:, 6].sum()):6d} "
              f"{int(r[:, 7].sum()):7d} {np.median(size):7.1f} {step.max():9.2f} bs  {st}"
              + (f"   (size up to {size.max():.0f} px)" if size.max() > 3 * np.median(size) else ""))

    print("\n4. Dense tracks vs my DVS reference (zone weight > 0.2 at the box centre, one-to-one per frame)")
    zs, rect, _ = zones(json.load(open(CUTS)))
    zone, coef = zs[scene]
    recs_all = reference_records(scene)
    got = defaultdict(Counter)  # DVS insect -> dense track counts
    got_frames = defaultdict(set)  # DVS insect -> frames with a dense box
    of_track = defaultdict(Counter)  # dense track -> DVS insect counts
    present = Counter()
    for f in range(first, last + 1):
        recs = defaultdict(list)
        for g in (f + K, f):
            for i, x in recs_all.get(g, {}).items():
                recs[i] += x
        for i in recs_all.get(f, {}):
            present[i] += 1
        r = rows[rows[:, 0] == f]
        if not len(r):
            continue
        ids, _, _ = assign(rect, zone, coef, [(b[1], b[2], b[3] - b[1], b[4] - b[2]) for b in r], recs) if recs else \
            (np.full(len(r), -1), None, None)
        for b, i in zip(r, ids):
            of_track[int(b[5])][int(i)] += 1
            if i >= 0 and i in recs_all.get(f, {}):
                got[int(i)][int(b[5])] += 1
                got_frames[int(i)].add(f)
    print(f"   {'DVS insect':>10s} {'DVS frames':>11s} {'boxes':>5s} {'size':>5s} | {'with dense box':>14s} | dense tracks")
    ref = np.load(f"results/tracking/reference_ids/ids/{scene}.npz")["ids"]
    ref = ref[(ref[:, 0] >= first) & (ref[:, 0] <= last)]
    dvs = {}
    for i in np.unique(ref[:, 5]).astype(int).tolist():
        q = ref[ref[:, 5] == i]
        n_with = sum(got[i].values())
        dvs[i] = dict(first=int(q[:, 0].min()), last=int(q[:, 0].max()), frames=present[i], certain=int(q[:, 6].sum()),
                      size=float(np.median(np.sqrt((q[:, 3] - q[:, 1]) * (q[:, 4] - q[:, 2])))), with_dense=n_with,
                      tracks=dict(got[i]))
        print(f"   {i:10d} {int(q[:, 0].min()):5d}-{int(q[:, 0].max()):5d} {present[i]:5d} {dvs[i]['size']:5.1f} | "
              f"{n_with:5d} = {100 * n_with / max(present[i], 1):4.0f}% | " +
              ", ".join(f"#{t}: {n}" for t, n in got[i].most_common()))
    print("   (size = median DVS box size in DVS px; frames where the DVS insect has a box)")
    print(f"\n   {'dense track':>11s} | DVS insects its boxes were given (-1 = in no DVS zone)")
    for t in tracks:
        print(f"   {t:11d} | " + ", ".join(f"{i}: {n}" for i, n in of_track[t].most_common()))

    for i, d in dvs.items():
        if d["frames"] >= 10 and d["with_dense"] < d["frames"] / 2:
            frs = [f for f in range(d["first"], d["last"] + 1) if i in recs_all.get(f, {}) and f not in got_frames[i]]
            pick = [frs[int(round(x))] for x in np.linspace(0, len(frs) - 1, 3)]
            missing_image(f"{OUT_DIR}/{clip}_missing_{i}.jpg", clip_dir, first, pick, i, rows, rect, zone, coef, recs_all,
                          [f"{clip}: DVS insect {i} (my DVS labels, frames {d['first']}-{d['last']}, "
                           f"{d['size']:.0f} DVS px) has a dense RGB box in {d['with_dense']} of its {d['frames']} "
                           "frames.",
                           "Three of its frames. Helper view: grey frame, green = motion, cyan = zones of all my "
                           "DVS insects, yellow = zone of this insect only; coloured boxes = dense tracks (#id).",
                           f"Left: whole frame (white box = crop). Right: crop {CROP_W} x {CROP_H} px around the "
                           f"strongest motion inside the yellow zone, {ZOOM}x enlarged.",
                           "Question: is there an insect in the yellow zone that the dense labels miss?"])
    json.dump(dict(offset=best, tracks=tracks, dvs=dvs), open(f"{OUT_DIR}/{clip}_summary.json", "w"), indent=1)
    print("\nbs = box sizes (centre step between two neighbouring frames / box size); keyfr. = keyframes; uncert. = "
          "boxes ticked uncertain.")


if __name__ == "__main__":
    main()
