"""
Score the rgb, fused and carried tracks of tracking/rgb_tracking.py on every frame of the four densely labelled clips.

Versions: main (uncertain boxes and DVS insects not visible in RGB ignored), strict (only uncertain
boxes ignored), sparse (earlier labels), and main on hand-placed frames only.

Output: results/tracking/dense_scores/
Run: python -m thesis.tracking.dense_scores [--seed 1|2]
"""

import json
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

from thesis.tracking import scores as s24
from thesis.tracking import joining as s25
from thesis.tracking import rgb_tracking as s26c
from thesis.data.dataset import RGB_W, RGB_H
from thesis.zones.zone import raw_to_rect
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS, save
from thesis.tracking.reference_ids import colour
from thesis.tracking.rgb_reference_ids import INSIDE, OUT_DIR as RGB_IDS_DIR, assign, reference_records, zones
from thesis.tracking.dense_labels_check import DENSE_DIR, read_cvat

from thesis.common import seeds as sd
OUT_DIR = sd.out("results/tracking/dense_scores")
CLIPS = ["6_h-h-h_1700-2199", "3_m-h-h_920-1169", "4_m-m-h_1432-1931", "1_l-l-l_7080-7579"]
NAMES = s26c.NAMES
ROW_H = 10  # timeline: px per dense track


def dense_reference(rows, frames):
    """As tracking/scores.py reference(): certain = visible boxes not ticked uncertain (ids = CVAT track), ignored = uncertain."""
    certain = defaultdict(lambda: (np.zeros(0, int), np.zeros((0, 4))))
    unc = defaultdict(lambda: np.zeros((0, 4)))
    for f in frames:
        r = rows[rows[:, 0] == f]
        ok = r[:, 7] == 0
        certain[f] = (r[ok, 5].astype(int), r[ok, 1:5])
        unc[f] = r[~ok, 1:5]
    keys = {f for f in frames if (rows[:, 0] == f).any() and rows[rows[:, 0] == f, 6].all()}
    return certain, unc, keys


def dvs_only(rows, frames, rect, zone, coef, recs_all):
    """frame -> records of the DVS insects with no dense box in that frame (tracking/rgb_reference_ids.py rule), {id: [records]}."""
    out = {}
    for f in frames:
        recs = defaultdict(list)
        for g in (f + K, f):
            for i, x in recs_all.get(g, {}).items():
                recs[i] += x
        r = rows[rows[:, 0] == f]  # every visible dense box, uncertain ones too: they cover an insect as well
        got = set()
        if len(r) and recs:
            ids, _, _ = assign(rect, zone, coef, [(b[1], b[2], b[3] - b[1], b[4] - b[2]) for b in r], recs)
            got = {int(i) for i in ids if i >= 0}
        out[f] = {i: x for i, x in recs.items() if i not in got}
    return out


def drop_dvs_only(hyps, certain, hidden, rect, zone, coef, frames):
    """Main version: drop track boxes in the zone of a DVS-only insect, unless inside a dense label's circle."""
    out, n_drop = {}, 0
    for f in frames:
        ids, boxes = hyps[f]
        if not len(boxes) or not hidden[f]:
            out[f] = (ids, boxes)
            continue
        px = np.c_[np.clip((boxes[:, 0] + boxes[:, 2]) / 2, 0, RGB_W - 1), np.clip((boxes[:, 1] + boxes[:, 3]) / 2, 0, RGB_H - 1)]
        pts = raw_to_rect(rect, px.astype(int).astype(float))  # box centre pixel, as in tracking/rgb_reference_ids.py
        w = np.max([zone.weights(pts, x, coef, True) for x in hidden[f].values()], axis=0).reshape(len(boxes))
        near = ~np.isnan(s24.circle_dist(certain[f][1], boxes)).all(0) if len(certain[f][1]) else np.zeros(len(boxes), bool)
        drop = (w > INSIDE) & ~near
        n_drop += int(drop.sum())
        out[f] = (ids[~drop], boxes[~drop])
    return out, n_drop


def id_check(scene, first, last, rows):
    """Pairs (rgb_reference_ids ID, dense track) of the earlier labels with a clear ID; a pair agrees if both point to each other as most common."""
    old = np.load(f"{RGB_IDS_DIR}/rgb_ids/{scene}.npz")["ids"]
    old = old[(old[:, 0] >= first) & (old[:, 0] <= last) & (old[:, 6] == 0)]
    pairs = []
    for f, x1, y1, x2, y2, i in old[:, :6]:
        d = rows[rows[:, 0] == f]
        if not len(d):
            continue
        dist = np.hypot((d[:, 1] + d[:, 3]) / 2 - (x1 + x2) / 2, (d[:, 2] + d[:, 4]) / 2 - (y1 + y2) / 2)
        if dist.min() <= np.hypot(x2 - x1, y2 - y1) / 2:
            pairs.append((int(i), int(d[dist.argmin(), 5]), int(f)))
    c = Counter((i, t) for i, t, _ in pairs)
    span = {k: (min(f for i, t, f in pairs if (i, t) == k), max(f for i, t, f in pairs if (i, t) == k)) for k in c}
    best_t = {i: max((n, t) for (j, t), n in c.items() if j == i)[1] for i, _ in c}
    best_i = {t: max((n, i) for (i, u), n in c.items() if u == t)[1] for _, t in c}
    agree = sum(n for (i, t), n in c.items() if best_t[i] == t and best_i[t] == i)
    return dict(labels=len(old), pairs=len(pairs), agree=agree, table={f"{i}->{t}": [n, *span[(i, t)]] for (i, t), n in c.items()})


def timeline(clip, accs, certain, frames):
    """One block per tracker, one row per dense track; x = every clip frame."""
    tracks = sorted({int(i) for f in frames for i in certain[f][0]})
    y_of = {t: i for i, t in enumerate(tracks)}
    width = 1250 if len(frames) > 250 else 1000
    px = width / len(frames)
    blocks = []
    for name, acc in accs:
        img = np.full((ROW_H * len(tracks) + 4, width, 3), 25, np.uint8)
        ev = acc.mot_events.reset_index()
        ev = ev[ev.Type.isin(["MATCH", "SWITCH", "MISS"])]
        for f, o, h, t in zip(ev.FrameId, ev.OId, ev.HId, ev.Type):
            x0 = int((int(f) - frames[0]) * px)
            y = ROW_H * y_of[int(o)] + 2
            cv2.rectangle(img, (x0, y), (max(x0, int(x0 + px) - 1), y + ROW_H - 3),
                          (90, 90, 90) if t == "MISS" else colour(int(h)), -1)
        head = np.zeros((24, width, 3), np.uint8)
        cv2.putText(head, f"{name}: {int((ev.Type == 'SWITCH').sum())} ID switches", (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        blocks += [head, img]
    save(f"{OUT_DIR}/{clip}_timeline.jpg", np.vstack(blocks),
         [f"{clip}: RGB tracks against my dense labels, main version.",
          f"One row per dense track ({len(tracks)}), x = every video frame {frames[0]}-{frames[-1]} ({len(frames)}).",
          "Blocks from top: rgb (RGB only), fused (fused detector), carried (DVS tracks into RGB).",
          "Colour = the track ID that holds the insect in that frame (colours can repeat);",
          "grey = labelled but no track box on it (miss); dark = not labelled in that frame.",
          "One colour per row = good; a colour change inside a row = ID switch."])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    zs, rect, _ = zones(json.load(open(CUTS)))
    settings = json.load(open(f"{s26c.OUT_DIR}/settings.json"))
    out, ids_out = {}, {}
    print("Dense clips: reference = my CVAT tracks; trackers of tracking/rgb_tracking.py, cut-off (a), unchanged\n")
    for clip in CLIPS:
        scene, rng = clip.rsplit("_", 1)
        first, last = map(int, rng.split("-"))
        frames = list(range(first, last + 1))
        zone, coef = zs[scene]
        rows, _ = read_cvat(f"{DENSE_DIR}/{clip}/annotations.xml", first)
        ref = dense_reference(rows, frames)
        hidden = dvs_only(rows, frames, rect, zone, coef, reference_records(scene))

        tr = {n: np.load(f"{s26c.OUT_DIR}/tracks/{scene}_{n}.npz")["tracks"] for n in ("rgb", "fused")}
        det = np.load(sd.rgb_all(scene, "fused"))["det"]
        dvs = np.load(f"{s25.OUT_DIR}/tracks/{scene}.npz")["tracks"]
        tr["carried"] = s26c.carry(dvs, det, settings["carried"][scene]["detector_cut_a"], rect, zone, coef, frames)

        sp_ref, sp_frames, _ = s26c.rgb_reference(scene)
        sp_frames = [f for f in sp_frames if first <= f <= last]
        keys = sorted(ref[2])
        accs = []
        for name in NAMES:
            hyps = s26c.hyps_of(tr[name])
            main_h, n_drop = drop_dvs_only(hyps, ref[0], hidden, rect, zone, coef, frames)
            res, acc = s24.evaluate(ref, main_h, frames)
            res["dropped_dvs_only"] = n_drop
            out[f"{clip}/main/{name}"] = res
            accs.append((name, acc))
            out[f"{clip}/strict/{name}"] = s24.evaluate(ref, hyps, frames)[0]
            out[f"{clip}/keyframes/{name}"] = s24.evaluate(ref, main_h, keys)[0]
            out[f"{clip}/sparse/{name}"] = s24.evaluate(sp_ref, hyps, sp_frames)[0]
        out[f"{clip}/main/dvs"] = s24.evaluate(s24.reference(scene), s26c.hyps_of(dvs), frames)[0]
        ids_out[clip] = id_check(scene, first, last, rows)
        timeline(clip, accs, ref[0], frames)
        n_hidden = sum(len(h) for h in hidden.values())
        out[f"{clip}/info"] = dict(frames=len(frames), sparse_frames=len(sp_frames), keyframe_frames=len(keys),
                                   dense_boxes=int((rows[:, 7] == 0).sum()), uncertain=int(rows[:, 7].sum()),
                                   dvs_only_insect_frames=n_hidden)
        print(f"{clip}: {len(frames)} frames, {int((rows[:, 7] == 0).sum())} dense boxes (+{int(rows[:, 7].sum())} "
              f"uncertain), {len(np.unique(rows[:, 5]))} tracks; {n_hidden} insect-frames of DVS insects with no dense "
              f"box; sparse: {len(sp_frames)} labelled frames; hand-placed frames: {len(keys)}", flush=True)
    json.dump(dict(scores=out, id_check=ids_out), open(f"{OUT_DIR}/scores.json", "w"), indent=1, default=float)

    print("\nMAIN: every frame of the clip, uncertain boxes and DVS-only insects ignored")
    print(f"{'clip':18s} {'tracker':8s} | {'IDF1':>5s} | {'IDrec':>5s} {'IDprec':>6s} | {'HOTA':>5s} {'DetA':>5s} "
          f"{'AssA':>5s} | {'MOTA':>6s} | {'found':>5s} {'right':>5s} | {'IDsw':>4s} {'Frag':>4s} | {'tracks':>6s} "
          f"{'insects':>7s} | dropped")
    for clip in CLIPS:
        for name in (*NAMES, "dvs"):
            r = out[f"{clip}/main/{name}"]
            print(f"{clip:18s} {name:8s} | {100 * r['idf1']:5.1f} | {100 * r['idr']:5.1f} {100 * r['idp']:6.1f} | "
                  f"{100 * r['HOTA']:5.1f} {100 * r['DetA']:5.1f} {100 * r['AssA']:5.1f} | {100 * r['mota']:6.1f} | "
                  f"{100 * r['recall']:5.1f} {100 * r['precision']:5.1f} | {int(r['num_switches']):4d} "
                  f"{int(r['num_fragmentations']):4d} | {r['tracks']:6d} {r['insects']:7d} | "
                  + (f"{r['dropped_dvs_only']:5d}" if name != "dvs" else "    -"))
        print()
    print("mean over the four clips (main):")
    for name in (*NAMES, "dvs"):
        m = lambda k: 100 * np.nanmean([out[f"{c}/main/{name}"][k] for c in CLIPS])  # nan: no track box at all
        print(f"   {name:8s}: IDF1 {m('idf1'):5.1f}, HOTA {m('HOTA'):5.1f}, AssA {m('AssA'):5.1f}, found "
              f"{m('recall'):5.1f}, right {m('precision'):5.1f}")

    print("\nIDF1 % in the four versions (main = dense, DVS-only ignored | strict = dense, nothing extra ignored | "
          "hand-placed frames | sparse = earlier labels in the clip, as tracking/rgb_tracking.py)")
    print(f"{'clip':18s} {'tracker':8s} | {'main':>5s} {'strict':>6s} {'hand':>5s} {'sparse':>6s} | "
          f"{'IDsw main':>9s} {'sparse':>6s}")
    for clip in CLIPS:
        for name in NAMES:
            g = lambda v, k="idf1": out[f"{clip}/{v}/{name}"][k]
            print(f"{clip:18s} {name:8s} | {100 * g('main'):5.1f} {100 * g('strict'):6.1f} {100 * g('keyframes'):5.1f} "
                  f"{100 * g('sparse'):6.1f} | {int(g('main', 'num_switches')):9d} {int(g('sparse', 'num_switches')):6d}")
        print()
    print("mean:   " + " | ".join(f"{name} " + " ".join(f"{100 * np.mean([out[f'{c}/{v}/{name}']['idf1'] for c in CLIPS]):4.1f}"
                                                         for v in ("main", "strict", "keyframes", "sparse"))
                                  for name in NAMES))

    print("\nID check: earlier labels with a clear tracking/rgb_reference_ids.py ID vs my dense tracks")
    for clip, d in ids_out.items():
        print(f"   {clip:18s}: {d['labels']} labels with a clear ID, {d['pairs']} with a dense box, {d['agree']} agree "
              f"({100 * d['agree'] / max(d['pairs'], 1):.0f} %); pairs rgb_reference_ids ID->dense track: "
              + ", ".join(f"{k}: {n} ({a}-{b})" for k, (n, a, b) in sorted(d["table"].items())))
    print("   (pairs: rgb_reference_ids ID -> dense track: labels (first-last frame). A pair 'disagrees' when one rgb_reference_ids ID maps to two "
          "tracks or one track to two rgb_reference_ids IDs; if their frame ranges do not overlap, that is a join or split of the "
          "same kind as in my labels, not a wrong ID)")

    print("\nIDF1 = of 100 boxes (labels and track boxes), how many are on the right insect under its one track. "
          "IDrec / IDprec = the same counted on the labels / on the track boxes.")
    print("HOTA = one number for finding insects (DetA) and keeping them under one ID (AssA). found / right = of 100 "
          "labels, how many got a track box / of 100 track boxes, how many are on a label.")
    print("IDsw = ID switches, Frag = an insect's matched stretch broken. tracks = track IDs on these frames, insects "
          "= dense tracks (labelled insects). dropped = track boxes removed because they sit in the zone of a DVS "
          "insect with no dense box.")
    print("dvs = the tracking/joining.py DVS tracks in the DVS image against my DVS labels (tracking/reference_ids.py reference) on the same frame "
          "numbers, for orientation (its own reference, not the dense labels).")
    print("Four clips, 19 labelled insects: a closer look at the same trackers, not a new benchmark.")


if __name__ == "__main__":
    main()
