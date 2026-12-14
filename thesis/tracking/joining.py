"""
Join track pieces of one insect (stitching) and merge duplicate tracks.

A track end and a later track start are joined one-to-one if the gap is at most MAX_GAP seconds
and the start lies within DIST box sizes of the predicted end; gap frames are filled on a
straight line. MAX_GAP x DIST is chosen per scene by mean IDF1 on the other five scenes.

Output: results/tracking/joining/ (tracks/<scene>.npz, search.json, scores.json, images)
Run: python -m thesis.tracking.joining [--seed 1|2]
"""

import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from thesis.tracking import tracker as s19
from thesis.tracking import scores as s24
from thesis.data.dataset import read_frame
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import detections
from thesis.tracking.tracker import TIMES, save

from thesis.common import seeds as sd
OUT_DIR = sd.out("results/tracking/joining")
GRID = dict(MAX_GAP=[0.5, 1.0, 2.0, 4.0, 8.0, 16.0], DIST=[2.0, 3.0, 5.0, 8.0])
END_FIT = 5  # detected boxes for the speed and size at a track end
MIN_RUN = 10  # merge: frames in a row on the same spot (0.1 s)
_merge_cache = {}


def find_duplicate(tracks):
    """First (older, younger) pair of tracks on the same spot MIN_RUN frames in a row, or None."""
    by_frame = defaultdict(list)
    for k, r in enumerate(tracks):
        by_frame[int(r[0])].append(k)
    first = {int(i): tracks[tracks[:, 6] == i, 0].min() for i in np.unique(tracks[:, 6])}
    run, prev = defaultdict(int), None
    for f in sorted(by_frame):
        ks = by_frame[f]
        if prev is None or f != prev + 1 or len(ks) < 2:  # a frame without both boxes ends every run
            run.clear()
        prev = f
        if len(ks) < 2:
            continue
        rows = tracks[ks]
        c = np.c_[(rows[:, 1] + rows[:, 3]) / 2, (rows[:, 2] + rows[:, 4]) / 2]
        size = np.sqrt(np.maximum((rows[:, 3] - rows[:, 1]) * (rows[:, 4] - rows[:, 2]), 1))
        now = set()
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                ia, ib = int(rows[a, 6]), int(rows[b, 6])
                if ia != ib and np.hypot(*(c[a] - c[b])) < (size[a] + size[b]) / 2:
                    now.add(tuple(sorted((ia, ib))))
        for p in list(run):
            if p not in now:
                del run[p]
        for p in now:
            run[p] += 1
            if run[p] >= MIN_RUN:
                a, b = p
                return (a, b) if (first[a], a) <= (first[b], b) else (b, a)
    return None


def merge_duplicates(tracks):
    """Merge duplicate tracks (tracking/tracker.py columns). Returns (tracks, merges [(older, younger)])."""
    key = (tracks.shape, hash(tracks.tobytes()))
    if key in _merge_cache:
        return _merge_cache[key]
    out, merges = tracks.copy(), []
    while len(out):
        p = find_duplicate(out)
        if p is None:
            break
        old, young = p
        merges.append(p)
        both = defaultdict(list)
        for k in np.flatnonzero(np.isin(out[:, 6], p)):
            both[int(out[k, 0])].append(k)
        drop = []
        for ks in both.values():
            if len(ks) == 2:  # keep detected, then more confident, then the older track's box
                ks = sorted(ks, key=lambda k: (out[k, 7], out[k, 8], out[k, 6] == old), reverse=True)
                drop.append(ks[1])
        out[out[:, 6] == young, 6] = old
        out = np.delete(out, drop, axis=0)
    if len(out):
        conf = {i: out[(out[:, 6] == i) & (out[:, 7] == 1), 8].mean() for i in np.unique(out[:, 6])}
        out[:, 5] = [conf[i] for i in out[:, 6]]
    _merge_cache[key] = (out, merges)
    return out, merges


def ends_and_starts(tracks, times):
    """Per track: end time, end centre, end speed, end size, start time, start centre."""
    out = {}
    for i in np.unique(tracks[:, 6]):
        k = tracks[(tracks[:, 6] == i) & (tracks[:, 7] == 1)]
        k = k[np.argsort(k[:, 0])]
        c = np.c_[(k[:, 1] + k[:, 3]) / 2, (k[:, 2] + k[:, 4]) / 2]
        t = times[k[:, 0].astype(int)]
        last = slice(-END_FIT, None)
        v = np.polyfit(t[last] - t[-1], c[last], 1)[0] if len(k) >= 2 and np.ptp(t[last]) > 0 else np.zeros(2)
        size = float(np.median(np.sqrt((k[last, 3] - k[last, 1]) * (k[last, 4] - k[last, 2]))))
        out[int(i)] = dict(t_end=t[-1], c_end=c[-1], v=v, size=size, t_start=t[0], c_start=c[0],
                           box_end=k[-1], box_start=k[0])
    return out


def stitch(tracks, times, max_gap, dist):
    """Merge duplicates, then join track pieces. Returns the new tracks (columns of tracking/tracker.py + the tracking/choose_settings.py piece ID,
    after merging) and the joins [(a, b)]."""
    if len(tracks):
        tracks = merge_duplicates(tracks[:, :9])[0]
    if max_gap == 0 or not len(tracks):
        return np.c_[tracks, tracks[:, 6]], []
    info = ends_and_starts(tracks, times)
    ids = sorted(info)
    cost = np.full((len(ids), len(ids)), np.inf)
    for a, ia in enumerate(ids):
        A = info[ia]
        for b, ib in enumerate(ids):
            B = info[ib]
            gap = B["t_start"] - A["t_end"]
            if a == b or not 0 < gap <= max_gap:
                continue
            d = min(np.hypot(*(A["c_end"] + A["v"] * gap - B["c_start"])), np.hypot(*(A["c_end"] - B["c_start"])))
            if d <= dist * A["size"]:
                cost[a, b] = d
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
    joins = [(ids[a], ids[b]) for a, b in zip(rows, cols) if np.isfinite(cost[a, b])]

    new_id = {i: i for i in ids}  # follow the chains
    nxt = dict(joins)
    starts = set(ids) - set(nxt.values())
    for s in starts:
        i = s
        while i in nxt:
            i = nxt[i]
            new_id[i] = s
    fill = []
    for ia, ib in joins:
        A, B = info[ia]["box_end"], info[ib]["box_start"]
        f0, f1 = int(A[0]), int(B[0])
        for f in range(f0 + 1, f1):
            w = (times[f] - times[f0]) / (times[f1] - times[f0])
            fill.append([f, *((1 - w) * A[1:5] + w * B[1:5]), A[5], ia, 0, 0.0])
    out = np.r_[tracks, np.array(fill).reshape(-1, 9)]
    out = np.c_[out, out[:, 6]]
    out[:, 6] = [new_id[int(i)] for i in out[:, 6]]
    conf = {i: out[(out[:, 6] == i) & (out[:, 7] == 1), 8].mean() for i in np.unique(out[:, 6])}
    out[:, 5] = [conf[i] for i in out[:, 6]]
    return out[np.lexsort((out[:, 6], out[:, 0]))], joins


def as_hyps(tracks):
    return s24.sources({"tracker": np.c_[tracks[:, :6], tracks[:, 6]]}, {"tracker": -np.inf})["tracker"]


def reference_of_tracks(tracks, ref):
    """Track id -> reference insect most of its boxes are matched to (circle rule), or None."""
    certain = ref[0]
    votes = {}
    for row in tracks:
        g_ids, g_boxes = certain[int(row[0])]
        if not len(g_ids):
            continue
        d = s24.circle_dist(g_boxes, row[None, 1:5])[:, 0]
        if np.isfinite(d).any():
            votes.setdefault(int(row[6]), Counter())[int(g_ids[np.nanargmin(d)])] += 1
    return {i: c.most_common(1)[0][0] for i, c in votes.items()}


def join_image(scene, tracks, joins, times, ref_of):
    """The right join with the longest gap: last box of A, middle of the gap, first box of B."""
    best = None
    for a, b in joins:
        ra, rb = ref_of.get(a), ref_of.get(b)
        if ra is not None and ra == rb:
            f0 = int(tracks[(tracks[:, 9] == a) & (tracks[:, 7] == 1), 0].max())
            f1 = int(tracks[(tracks[:, 9] == b) & (tracks[:, 7] == 1), 0].min())
            if best is None or times[f1] - times[f0] > best[0]:
                best = (times[f1] - times[f0], a, b, f0, f1)
    if best is None:
        print(f"  {scene}: no right join, no join image")
        return
    gap, a, b, f0, f1 = best
    mid = (f0 + f1) // 2
    shown = tracks[:, :9]
    panels = [s19.draw(read_frame(scene, "dvs", f), shown, f) for f in (f0, mid, f1)]
    tid = int(tracks[tracks[:, 9] == a, 6][0])
    save(f"{OUT_DIR}/{scene}_join.jpg", np.vstack(panels),
         [f"{scene}: two track pieces joined into track {tid} (pieces {a} and {b} of tracking/choose_settings.py), both on reference "
          f"insect {ref_of[a]}.",
          f"Top: DVS frame {f0}, last detection of piece {a}. Middle: frame {mid}, in the gap. Bottom: frame {f1}, "
          f"first detection of piece {b}.",
          f"The gap is {f1 - f0 - 1} frames = {1000 * gap:.0f} ms, longer than the tracker's own 200 ms; the "
          "stitching filled it with straight-line boxes.", s19.LEGEND])


def main():
    os.makedirs(f"{OUT_DIR}/tracks", exist_ok=True)
    times = np.load(TIMES)
    cut = json.load(open(f"{s24.OUT_DIR}/cutoffs.json"))
    n_video = {s: int(detections(s)[1]) for s in SCENES}
    refs = {s: s24.reference(s) for s in SCENES}
    base = {}
    for version in ("a", "b"):
        for s in SCENES:
            tr = np.load(f"{s24.TRACKS}/{s}.npz")["tracks"]
            base[(version, s)] = tr[tr[:, 5] >= cut[version][s]["tracker"]]

    combos = [dict(MAX_GAP=0.0, DIST=0.0)] + [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    idf1 = np.zeros((len(combos), len(SCENES)))
    print(f"1. {len(combos)} settings (first = no stitching) x {len(SCENES)} scenes, IDF1 on all frames, cut-off (a)",
          flush=True)
    for i, c in enumerate(combos):
        for j, s in enumerate(SCENES):
            tr, _ = stitch(base[("a", s)], times[s], c["MAX_GAP"], c["DIST"])
            idf1[i, j] = s24.evaluate(refs[s], as_hyps(tr), range(n_video[s]))[0]["idf1"]
        print(f"   {c}: " + " ".join(f"{100 * x:5.1f}" for x in idf1[i]), flush=True)
    json.dump(dict(scenes=SCENES, combos=combos, idf1=idf1.round(4).tolist()),
              open(f"{OUT_DIR}/search.json", "w"), indent=1)

    chosen = {}
    print("\nchosen on the other five scenes (mean IDF1 there):")
    for j, s in enumerate(SCENES):
        others = np.delete(idf1, j, axis=1).mean(1)
        chosen[s] = combos[int(others.argmax())]
        print(f"   {s}: gap up to {chosen[s]['MAX_GAP']:g} s, within {chosen[s]['DIST']:g} box sizes "
              f"({100 * others.max():.1f}; no stitching there: {100 * others[0]:.1f})")

    print("\nmerged duplicate tracks (cut-off (a), before joining), checked with the reference IDs:")
    merge_out = {}
    for s in SCENES:
        tr0 = base[("a", s)]
        _, merges = merge_duplicates(tr0[:, :9])
        ref_of = reference_of_tracks(tr0, refs[s])
        v = Counter("unknown" if ref_of.get(a) is None or ref_of.get(b) is None else
                    "right" if ref_of[a] == ref_of[b] else "wrong" for a, b in merges)
        merge_out[s] = dict(merges=len(merges), **v)
        print(f"   {s}: {len(merges):3d} merges: right {v['right']}, wrong {v['wrong']}, unknown {v['unknown']}")
    json.dump(merge_out, open(f"{OUT_DIR}/merges.json", "w"), indent=1)

    out = {}
    print("\n2. Left-out scene, tracking/scores.py tracker -> stitched, cut-off (a) MAIN / (b) optimistic")
    print(f"{'scene':8s} {'':2s} {'frames':9s} | {'IDF1 %':>13s} | {'IDrec %':>13s} | {'IDprec %':>13s} | "
          f"{'HOTA %':>13s} | {'AssA %':>13s} | {'ID switches':>11s} | {'Frag':>11s} | {'tracks':>11s} | insects | "
          f"joins: right wrong unknown")
    for s in SCENES:
        for version in ("a", "b"):
            tr0 = base[(version, s)]
            tr, joins = stitch(tr0, times[s], chosen[s]["MAX_GAP"], chosen[s]["DIST"])
            ref_of = reference_of_tracks(tr0, refs[s])
            verdict = Counter("unknown" if ref_of.get(a) is None or ref_of.get(b) is None else
                              "right" if ref_of[a] == ref_of[b] else "wrong" for a, b in joins)
            if version == "a":
                np.savez_compressed(f"{OUT_DIR}/tracks/{s}.npz", tracks=tr[:, :9])
            subsets = {"all": range(n_video[s]), "keyframes": sorted(f for f in refs[s][2] if f < n_video[s])}
            for sub, frames in subsets.items():
                r0 = s24.evaluate(refs[s], as_hyps(tr0), frames)[0]
                r1, acc = s24.evaluate(refs[s], as_hyps(tr), frames)
                out[f"{s}/{version}/{sub}"] = dict(before=r0, after=r1, joins=dict(verdict), settings=chosen[s])
                pc = lambda k: f"{100 * r0[k]:5.1f} -> {100 * r1[k]:5.1f}"
                nc = lambda k: f"{int(r0[k]):4d} -> {int(r1[k]):4d}"
                print(f"{s:8s} {version:2s} {sub:9s} | {pc('idf1')} | {pc('idr')} | {pc('idp')} | {pc('HOTA')} | "
                      f"{pc('AssA')} | {nc('num_switches')} | {nc('num_fragmentations')} | {r0['tracks']:4d} -> "
                      f"{r1['tracks']:4d} | {r1['insects']:7d} | {verdict['right']:5d} {verdict['wrong']:5d} "
                      f"{verdict['unknown']:7d}")
                if version == "a" and sub == "all":
                    s24_out, s24.OUT_DIR = s24.OUT_DIR, OUT_DIR
                    s24.timeline(s, acc, refs[s], r1["tracks"])
                    s24.OUT_DIR = s24_out
                    if s in ("1_l-l-l", "3_m-h-h", "6_h-h-h"):
                        join_image(s, tr, joins, times[s], ref_of)
    json.dump(out, open(f"{OUT_DIR}/scores.json", "w"), indent=1, default=float)
    print("\nIDF1 = of 100 boxes, how many are on the right insect under its one track; IDrec / IDprec = the same "
          "counted on the human boxes / on the tracker boxes; AssA = the ID-keeping part of HOTA.")
    print("tracks = number of track IDs (compare with insects = reference insects with a certain box). joins = "
          "pieces joined; right = both pieces mostly on the same reference insect, wrong = on two different ones, "
          "unknown = a piece on no reference insect (e.g. a false track).")
    print("Settings chosen by IDF1 on the other five scenes; the cut-off is the one of tracking/scores.py and not changed.")


if __name__ == "__main__":
    main()
