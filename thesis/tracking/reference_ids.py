"""
Reference insect IDs: link the human DVS boxes from frame to frame.

Linking: constant-speed prediction, cost = centre distance + size change, gate of GATE box sizes,
one-to-one assignment, gaps up to MAX_GAP seconds. Checks: straight-line fill, row order,
scene 6 privacy masks.

Output: results/tracking/reference_ids/ids/<scene>.npz
  ids (n, 10) = frame, x1, y1, x2, y2, insect ID, certain, keyframe, ambiguous link, csv row
Run: python -m thesis.tracking.reference_ids
"""

import json
import os

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from thesis.data import scene6 as s6
from thesis.data.dataset import DATA_DIR, read_frame
from thesis.zones.final_zones import SCENES
from thesis.tracking.tracker import TIMES, save

OUT_DIR = "results/tracking/reference_ids"
GATE = 5.0  # box sizes
MAX_GAP = 0.5  # seconds
AMBIGUOUS = 0.5  # box sizes
STRAIGHT_TOL = 0.5  # px
N_CROSS = 3  # crossing images per scene
WHITE = (255, 255, 255)


def load(scene, n_frames):
    """All annotation rows on video frames (scene 3 has 2 rows at frame 8201, after the last video frame)."""
    a = pd.read_csv(f"{DATA_DIR}/{scene}_annotation.csv")
    a = a[a.frame_index < n_frames]
    out = np.c_[a.frame_index, a.left, a.top, a.left + a.width, a.top + a.height,
                np.zeros(len(a)), a.confidence == "certain", a.is_keyframe.astype(str) == "True",
                np.zeros(len(a)), np.arange(len(a))].astype(float)
    return out[np.argsort(out[:, 0], kind="stable")]


def centres(b):
    return np.c_[(b[:, 1] + b[:, 3]) / 2, (b[:, 2] + b[:, 4]) / 2]


def sizes(b):
    return np.sqrt((b[:, 3] - b[:, 1]) * (b[:, 4] - b[:, 2]))


def link(rows, times):
    """Fill the ID and ambiguous columns of rows. Returns counts of the linking."""
    live, n_id = [], 0
    n = dict(links=0, ambiguous=0, gap_links=0, far=0)
    frames, first = np.unique(rows[:, 0].astype(int), return_index=True)
    for fr, a, b in zip(frames, first, np.r_[first[1:], len(rows)]):
        t, d = times[fr], rows[a:b]
        live = [k for k in live if t - k["t"] <= MAX_GAP]
        c, sz = centres(d), sizes(d)
        dist = np.full((len(live), len(d)), np.inf)
        for i, k in enumerate(live):
            dist[i] = np.minimum(np.hypot(*(k["c"] + k["v"] * (t - k["t"]) - c).T), np.hypot(*(k["c"] - c).T))
        old_size = np.array([k["size"] for k in live])[:, None]
        cost = dist + np.abs(old_size - sz[None])
        ok = dist <= GATE * old_size
        linked = np.zeros(len(d), bool)
        if live:
            for i, j in zip(*linear_sum_assignment(np.where(ok, cost, 1e9))):
                if not ok[i, j]:
                    continue
                k, linked[j] = live[i], True
                alt = np.r_[np.delete(cost[i], j)[np.delete(ok[i], j)], np.delete(cost[:, j], i)[np.delete(ok[:, j], i)]]
                amb = bool(len(alt) and alt.min() - cost[i, j] < AMBIGUOUS * k["size"])
                gap = fr - k["f"] > 1
                n["links"] += 1
                n["ambiguous"] += amb
                n["gap_links"] += gap
                n["far"] += dist[i, j] > k["size"]
                d[j, 5], d[j, 8] = k["id"], amb
                k["v"] = (c[j] - k["c"]) / (t - k["t"])
                k.update(c=c[j], t=t, f=fr, size=float(sz[j]))
        for j in np.nonzero(~linked)[0]:
            d[j, 5] = n_id
            live.append(dict(id=n_id, c=c[j], v=np.zeros(2), t=t, f=fr, size=float(sz[j])))
            n_id += 1
    return n


def straight_check(rows):
    """Filled-in boxes whose ID has a box in the frame before and after: count, and how many are off the line."""
    n = bad = 0
    for i in np.unique(rows[:, 5]):
        r = rows[rows[:, 5] == i]
        c, f = centres(r), r[:, 0]
        for k in range(1, len(r) - 1):
            if r[k, 7] == 0 and f[k] - f[k - 1] == 1 and f[k + 1] - f[k] == 1:
                n += 1
                bad += np.hypot(*(c[k] - (c[k - 1] + c[k + 1]) / 2)) > STRAIGHT_TOL
    return n, bad


def row_order_check(rows):
    """Frame pairs f, f+1 with the same number (>= 2) of boxes: how many, and in how many the linking reorders them."""
    n = bad = 0
    frames, first = np.unique(rows[:, 0].astype(int), return_index=True)
    last = np.r_[first[1:], len(rows)]
    for k in range(len(frames) - 1):
        if frames[k + 1] - frames[k] != 1:
            continue
        a, b = rows[first[k]:last[k]], rows[first[k + 1]:last[k + 1]]
        if len(a) != len(b) or len(a) < 2:
            continue
        n += 1
        bad += not np.array_equal(a[np.argsort(a[:, 9]), 5], b[np.argsort(b[:, 9]), 5])
    return n, bad


def mask_check(rows):
    """Scene 6: ID starts and ends (not at the first / last annotated frame) within one box size of an active mask."""
    masks = s6.load_masks("dvs")
    first, last = rows[:, 0].min(), rows[:, 0].max()
    near, total = 0, 0
    for i in np.unique(rows[:, 5]):
        r = rows[rows[:, 5] == i]
        for row, inner in ((r[0], r[0, 0] > first), (r[-1], r[-1, 0] < last)):
            if not inner:
                continue
            total += 1
            (cx, cy), s = centres(row[None])[0], sizes(row[None])[0]
            near += any(int(row[0]) in m["frames"] and m["left"] - s <= cx <= m["right"] + s and
                        m["top"] - s <= cy <= m["bottom"] + s for m in masks.values())
    return near, total


def colour(i):
    hsv = np.uint8([[[int((i * 0.618034) % 1 * 180), 255, 255]]])  # neighbouring IDs get far-apart hues
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_ids(img, rows, f, tail=None):
    """Boxes of frame f coloured by ID with the ID number; optionally each ID's path over the frames in tail."""
    for i in np.unique(rows[rows[:, 0] == f, 5]):
        r = rows[rows[:, 5] == i]
        if tail is not None:
            p = centres(r[(r[:, 0] >= tail[0]) & (r[:, 0] <= tail[1])]).round().astype(np.int32)
            cv2.polylines(img, [p], False, colour(i), 1, cv2.LINE_AA)
        x1, y1, x2, y2 = r[r[:, 0] == f][0, 1:5]
        style = 1 if r[r[:, 0] == f][0, 6] else 2  # thin = certain, the thicker uncertain boxes stand out
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colour(i), style)
        cv2.putText(img, str(int(i)), (int(x2) + 3, int(y1) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour(i), 1,
                    cv2.LINE_AA)
    return img


def trajectory_image(scene, rows, times):
    """All trajectories of the scene on the DVS frame with the most IDs."""
    f = int(np.bincount(rows[:, 0].astype(int)).argmax())
    img = read_frame(scene, "dvs", f)
    for i in np.unique(rows[:, 5]):
        r = rows[rows[:, 5] == i]
        cv2.polylines(img, [centres(r).round().astype(np.int32)], False, colour(i), 1, cv2.LINE_AA)
        x, y = centres(r[:1])[0]
        cv2.putText(img, str(int(i)), (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour(i), 1,
                    cv2.LINE_AA)
    draw_ids(img, rows, f)
    n_id = len(np.unique(rows[:, 5]))
    save(f"{OUT_DIR}/{scene}_trajectories.jpg", img,
         [f"{scene}: all {n_id} reference IDs (linked human DVS boxes) on DVS frame {f}, the frame with most boxes "
          f"({int(np.sum(rows[:, 0] == f))}).",
          "Each line = the path of one ID over the whole video (centre of its boxes), one colour per ID; the number "
          "sits at the start of the path.",
          f"Boxes = the human boxes of frame {f} with their ID (thin = certain, thick = uncertain). Colours can "
          "repeat, the numbers do not.",
          f"Video {len(times)} frames = {times[-1] - times[0]:.0f} s; the background is only this one frame, the "
          "paths come from all frames."])


def closest_pairs(rows):
    """Per frame the closest two boxes of different IDs: (distance in box sizes, frame, id a, id b), closest first."""
    out = []
    frames, first = np.unique(rows[:, 0].astype(int), return_index=True)
    for fr, a, b in zip(frames, first, np.r_[first[1:], len(rows)]):
        if b - a < 2:
            continue
        d = rows[a:b]
        c, sz = centres(d), sizes(d)
        dist = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)) / np.minimum(sz[:, None], sz[None])
        dist[np.diag_indices(len(d))] = np.inf
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        out.append((float(dist[i, j]), int(fr), int(d[i, 5]), int(d[j, 5])))
    return sorted(out)


def cross_images(scene, rows, times):
    """The moments where two insects come closest (one image per meeting): three panels before, at, after."""
    picked = []
    for dist, f, a, b in closest_pairs(rows):
        if len(picked) == N_CROSS:
            break
        if all(abs(f - p[1]) > 50 for p in picked):
            picked.append((dist, f, a, b))
    for n, (dist, f, a, b) in enumerate(picked, 1):
        f0, f1 = max(f - 15, 0), min(f + 15, len(times) - 1)
        win = rows[(rows[:, 0] >= f0) & (rows[:, 0] <= f1) & np.isin(rows[:, 5], (a, b))]
        n_amb = int(win[:, 8].sum())
        panels = [draw_ids(read_frame(scene, "dvs", g), rows, g, tail=(f0, f1)) for g in (f0, f, f1)]
        y = int(centres(win).mean(0)[1])
        lo, hi = max(0, y - 120), min(panels[0].shape[0], y + 120)  # strip around the meeting, full image width
        save(f"{OUT_DIR}/{scene}_cross{n}.jpg", np.vstack([p[lo:hi] for p in panels]),
             [f"{scene}: meeting {n}, IDs {a} and {b} closest at DVS frame {f}, centres {dist:.1f} box sizes apart "
              f"(smaller box). Strip y {lo}-{hi}, full image width.",
              f"Top: frame {f0} ({1000 * (times[f] - times[f0]):.0f} ms before). Middle: frame {f}. Bottom: frame {f1} "
              f"({1000 * (times[f1] - times[f]):.0f} ms after).",
              f"Box = human box with its reference ID (thin = certain, thick = uncertain); line = the path of each "
              f"ID from frame {f0} to {f1}.",
              f"Ambiguous links of these two IDs here: {n_amb}. A swap would show as an ID jumping to the other "
              "insect between top and bottom."])


def main():
    os.makedirs(f"{OUT_DIR}/ids", exist_ok=True)
    times = np.load(TIMES)
    print(f"Linking: all human boxes, prediction with the last speed, gate {GATE:g} box sizes, gap up to "
          f"{1000 * MAX_GAP:.0f} ms, ambiguous if a second candidate is less than {AMBIGUOUS} box sizes worse\n")
    head = (f"{'scene':8s} | {'IDs':>4s} {'cert.':>5s} | {'length frames':>18s} | {'length s':>16s} | "
            f"{'links':>6s} {'ambig.':>6s} {'gap':>4s} {'>1 box':>6s} | {'straight: n, off':>16s} | "
            f"{'row order: n, differ':>20s}")
    print(head)
    lines, summary = [], {}
    for scene in SCENES:
        t = times[scene]
        rows = load(scene, len(t))
        n = link(rows, t)
        np.savez_compressed(f"{OUT_DIR}/ids/{scene}.npz", ids=rows)
        ids = np.unique(rows[:, 5])
        n_frames = np.array([np.sum(rows[:, 5] == i) for i in ids])
        secs = np.array([np.ptp(t[rows[rows[:, 5] == i, 0].astype(int)]) for i in ids])
        cert = np.array([rows[rows[:, 5] == i, 6].any() for i in ids])
        st, ro = straight_check(rows), row_order_check(rows)
        print(f"{scene:8s} | {len(ids):4d} {cert.sum():5d} | {np.median(n_frames):6.0f} {n_frames.min():4d} "
              f"{n_frames.max():6d} | {np.median(secs):5.2f} {secs.max():6.1f} {secs.sum():5.0f} | {n['links']:6d} "
              f"{n['ambiguous']:6d} {n['gap_links']:4d} {n['far']:6d} | {st[0]:7d} {st[1]:7d} | {ro[0]:9d} {ro[1]:9d}")
        short = int(np.sum(n_frames < 5))
        lines.append(f"   {scene}: {short} of {len(ids)} IDs have fewer than 5 boxes; "
                     f"{int(np.sum(~cert))} IDs have only uncertain boxes")
        summary[scene] = dict(ids=int(len(ids)), ids_with_certain=int(cert.sum()), **{k: int(v) for k, v in n.items()},
                              straight_checked=int(st[0]), straight_off=int(st[1]),
                              row_order_pairs=int(ro[0]), row_order_differ=int(ro[1]))
        if scene == s6.SCENE:
            near, total = mask_check(rows)
            lines.append(f"   {scene}: {near} of {total} ID starts/ends (inside the video) lie within one box size "
                         f"of an active privacy mask")
            summary[scene].update(mask_near=near, mask_total=total)
        trajectory_image(scene, rows, t)
        cp = closest_pairs(rows)
        lines.append(f"   {scene}: frames with two insects closer than 1 / 2 box sizes: "
                     f"{sum(p[0] < 1 for p in cp)} / {sum(p[0] < 2 for p in cp)}")
        if scene in ("3_m-h-h", "6_h-h-h") or n["ambiguous"]:
            cross_images(scene, rows, t)
    print("\n".join(lines))
    json.dump(summary, open(f"{OUT_DIR}/summary.json", "w"), indent=1)
    print("\nIDs = reference insects found by the linking; cert. = of these, with at least one certain box.")
    print("length frames = boxes per ID: median, shortest, longest. length s = time from first to last box: "
          "median, longest, sum over all IDs.")
    print("links = box joined to an existing ID; ambig. = of these, a second candidate was almost as close (a swap "
          "was possible); gap = link over skipped frames; >1 box = the box was more than one box size away from "
          "the predicted centre.")
    print("straight = filled-in boxes with a box of the same ID right before and after (n), and how many are not in "
          "the middle of these two (off): 0 means no swap inside a filled-in stretch.")
    print("row order = frame pairs with equal box count >= 2 (n), and how many where the linking disagrees with the "
          "row order of the csv.")


if __name__ == "__main__":
    main()
