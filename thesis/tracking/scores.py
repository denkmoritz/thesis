"""
Score the detector and the tracker against the reference insect IDs (tracking/reference_ids.py).

Match rule: box centre inside the smallest circle around the reference box; uncertain boxes are ignored.
Confidence cut-off: (a) best DVS F1 on the other five scenes, (b) best F1 on the scene itself.
Measures: IDF1, IDsw, Frag, MOTA (motmetrics), HOTA (TrackEval); all frames and hand-placed frames only.

Output: results/tracking/scores/ (scores.json, cutoffs.json, <scene>_timeline.jpg)
Run: python -m thesis.tracking.scores [--seed 1|2]
"""

import json
import os
import warnings
from collections import defaultdict

import cv2
import motmetrics as mm
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from trackeval.metrics import CLEAR, HOTA, Identity  # prints a harmless pycocotools note (BURST loader)

from thesis.zones.final_zones import SCENES
from thesis.common.scoring import best_f1
from thesis.zones.detector_zones import detections, detector_curve
from thesis.tracking.tracker import save
from thesis.tracking.reference_ids import OUT_DIR as IDS_DIR, centres, colour

from thesis.common import seeds as sd
OUT_DIR = sd.out("results/tracking/scores")
TRACKS = sd.out("results/tracking/choose_settings/tracks")
MM = ["idf1", "idr", "idp", "num_switches", "num_fragmentations", "mota", "recall", "precision"]
ROW_H = 6  # timeline: px per reference insect
UNMATCHABLE = 10 ** 9  # first dummy ID for boxes outside every reference circle


def reference(scene):
    """Certain boxes per frame as (ids, boxes), uncertain boxes per frame, hand-placed frames."""
    rows = np.load(f"{IDS_DIR}/ids/{scene}.npz")["ids"]
    certain, uncertain = defaultdict(lambda: (np.zeros(0, int), np.zeros((0, 4)))), defaultdict(lambda: np.zeros((0, 4)))
    for f in np.unique(rows[:, 0]).astype(int):
        r = rows[rows[:, 0] == f]
        c = r[r[:, 6] == 1]
        certain[f] = (c[:, 5].astype(int), c[:, 1:5])
        uncertain[f] = r[r[:, 6] == 0, 1:5]
    keys = {int(f) for f in np.unique(rows[:, 0]) if rows[rows[:, 0] == f, 7].all()}
    return certain, uncertain, keys


def raw(scene):
    """Detector rows and tracker rows as (n, 7) = frame, x1, y1, x2, y2, conf, id."""
    det = detections(scene)[0]
    tr = np.load(f"{TRACKS}/{scene}.npz")["tracks"]
    return {"detector": np.c_[det[:, :6], np.arange(len(det))], "tracker": tr[:, :7]}


def pooled_f1_cut(curves):
    """Cut-off with the best F1 over several scenes pooled (as zones/detector_zones.py best_f2, with F1)."""
    conf = np.concatenate([c[0] for c in curves])
    hit = np.concatenate([c[1] for c in curves])
    return best_f1(conf, hit, sum(c[2] for c in curves))[1]


def sources(rows, cut):
    """Per frame (ids, boxes) of every source, boxes with confidence >= its cut-off."""
    out = {}
    for name, r in rows.items():
        r = r[r[:, 5] >= cut[name]]
        frames, boxes, ids = r[:, 0], r[:, 1:5], r[:, 6].astype(int)
        per = defaultdict(lambda: (np.zeros(0, int), np.zeros((0, 4))))
        order = np.argsort(frames, kind="stable")
        f_sorted = frames[order].astype(int)
        uniq, first = np.unique(f_sorted, return_index=True)
        for f, a, b in zip(uniq, first, np.r_[first[1:], len(order)]):
            per[f] = (ids[order[a:b]], boxes[order[a:b]])
        out[name] = per
    return out


def drop_uncertain(hyp, unc):
    ids, boxes = hyp
    if not len(unc) or not len(boxes):
        return hyp
    c = centres(np.c_[np.zeros(len(boxes)), boxes])
    inside = ((c[:, None, 0] >= unc[None, :, 0]) & (c[:, None, 0] <= unc[None, :, 2]) &
              (c[:, None, 1] >= unc[None, :, 1]) & (c[:, None, 1] <= unc[None, :, 3])).any(1)
    return ids[~inside], boxes[~inside]


def circle_dist(gt, hyp):
    """Centre distance (n_gt, n_hyp), np.nan where the box centre is outside the circle around the reference box."""
    cg, ch = centres(np.c_[np.zeros(len(gt)), gt]), centres(np.c_[np.zeros(len(hyp)), hyp])
    d = np.hypot(*(cg[:, None] - ch[None]).transpose(2, 0, 1)).reshape(len(gt), len(hyp))
    r = np.hypot(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])[:, None] / 2
    return np.where(d <= r, d, np.nan)


def evaluate(ref, hyps, frames, compact=False):
    """motmetrics and TrackEval on the given frames. compact: boxes that can match nothing share dummy IDs (exact, keeps the IDF1 matrix small)."""
    certain, uncertain, _ = ref
    acc = mm.MOTAccumulator(auto_id=False)
    te = dict(gt_ids=[], tracker_ids=[], similarity_scores=[])
    n_boxes = 0
    for f in frames:
        g_ids, g_boxes = certain[f]
        h_ids, h_boxes = drop_uncertain(hyps[f], uncertain[f])
        d = circle_dist(g_boxes, h_boxes)
        n_boxes += len(h_ids)
        if compact:
            never = np.isnan(d).all(0)
            h_ids = h_ids.copy()
            h_ids[never] = UNMATCHABLE + np.arange(never.sum())
        acc.update(g_ids, h_ids, d, frameid=f)
        te["gt_ids"].append(g_ids)
        te["tracker_ids"].append(h_ids)
        te["similarity_scores"].append((~np.isnan(d)).astype(float))
    res = mm.metrics.create().compute(acc, metrics=MM, name="x").iloc[0].to_dict()

    # TrackEval wants IDs 0..n-1 per sequence
    for key, n_key in (("gt_ids", "num_gt_ids"), ("tracker_ids", "num_tracker_ids")):
        uniq = np.unique(np.concatenate(te[key])) if te[key] else np.zeros(0, int)
        te[key] = [np.searchsorted(uniq, x).astype(int) for x in te[key]]
        te[n_key] = len(uniq)
    te["num_gt_dets"] = int(sum(len(x) for x in te["gt_ids"]))
    te["num_tracker_dets"] = int(sum(len(x) for x in te["tracker_ids"]))
    te["num_timesteps"] = len(frames)
    hota = HOTA().eval_sequence(te)
    clear = CLEAR({"PRINT_CONFIG": False}).eval_sequence(te)
    ident = Identity({"PRINT_CONFIG": False}).eval_sequence(te)
    res.update(HOTA=float(np.mean(hota["HOTA"])), DetA=float(np.mean(hota["DetA"])),
               AssA=float(np.mean(hota["AssA"])), LocA=float(np.mean(hota["LocA"])),
               te_IDF1=float(ident["IDF1"]), te_MOTA=float(clear["MOTA"]), te_IDSW=int(clear["IDSW"]),
               tracks=n_boxes if compact else te["num_tracker_ids"], insects=te["num_gt_ids"],
               ref_boxes=te["num_gt_dets"], boxes=n_boxes)
    return res, acc


def timeline(scene, acc, ref, n_tracks):
    """One row per reference insect; x = annotated frames in time order (empty frames left out)."""
    certain = ref[0]
    frames = sorted(f for f in certain if len(certain[f][0]))
    x_of = {f: i for i, f in enumerate(frames)}
    ev = acc.mot_events.reset_index()
    ev = ev[ev.Type.isin(["MATCH", "SWITCH", "MISS"])]
    insects = sorted(ev.OId.unique(), key=lambda o: ev[ev.OId == o].FrameId.min())
    y_of = {o: i for i, o in enumerate(insects)}
    width = 1280
    img = np.full((ROW_H * len(insects) + 4, width, 3), 40, np.uint8)
    for f, o, h, t in zip(ev.FrameId, ev.OId, ev.HId, ev.Type):
        x = int(x_of[int(f)] * width / len(frames))
        y = ROW_H * y_of[o] + 2
        col = (90, 90, 90) if t == "MISS" else colour(int(h))
        cv2.line(img, (x, y), (x, y + ROW_H - 2), col, 1)
    sw = int((ev.Type == "SWITCH").sum())
    save(f"{OUT_DIR}/{scene}_timeline.jpg", img,
         [f"{scene}: tracker against the reference insects. One row per insect ({len(insects)}), in order of first "
          "appearance.",
          f"x = the {len(frames)} frames with a certain box, in time order (frames without one are left out).",
          "Colour = the track ID that holds the insect in that frame (one colour per track ID; colours can repeat); "
          "grey = no box on the insect (miss).",
          f"A good tracker gives one colour per row. A colour change inside a row = ID switch ({sw} here); grey "
          f"breaks = fragmentation. Tracks in the scene: {n_tracks}."])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = {s: raw(s) for s in SCENES}
    n_video = {s: int(detections(s)[1]) for s in SCENES}
    curves = {(s, n): detector_curve(s, r[:, :6], n_video[s]) for s in SCENES for n, r in rows[s].items()}
    cut = {"a": {}, "b": {}}
    print("Confidence cut-offs (a: best F1 on the other five scenes pooled; b: best F1 on the scene itself)")
    print(f"{'scene':8s} | {'a: detector':>11s} {'tracker':>8s} | {'b: detector':>11s} {'tracker':>8s}")
    for s in SCENES:
        cut["a"][s] = {n: pooled_f1_cut([curves[(o, n)] for o in SCENES if o != s]) for n in rows[s]}
        cut["b"][s] = {n: best_f1(*curves[(s, n)])[1] for n in rows[s]}
        print(f"{s:8s} | {cut['a'][s]['detector']:11.3f} {cut['a'][s]['tracker']:8.3f} | "
              f"{cut['b'][s]['detector']:11.3f} {cut['b'][s]['tracker']:8.3f}")
    json.dump(cut, open(f"{OUT_DIR}/cutoffs.json", "w"), indent=1)

    out = {}
    for scene in SCENES:
        ref = reference(scene)
        subsets = {"all": list(range(n_video[scene])), "keyframes": sorted(f for f in ref[2] if f < n_video[scene])}
        for version in ("a", "b"):
            hyps = sources(rows[scene], cut[version][scene])
            for sub, frames in subsets.items():
                for name in ("detector", "tracker"):
                    res, acc = evaluate(ref, hyps[name], frames, compact=name == "detector")
                    out[f"{scene}/{version}/{sub}/{name}"] = res
                    if version == "a" and sub == "all" and name == "tracker":
                        timeline(scene, acc, ref, res["tracks"])
        print(f"{scene} done", flush=True)
    with open(f"{OUT_DIR}/scores.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    for version, sub, title in (("a", "all", "(a) MAIN, cut-off from the other five scenes, ALL VIDEO FRAMES"),
                                ("a", "keyframes", "(a) MAIN, cut-off from the other five scenes, HAND-PLACED FRAMES"),
                                ("b", "all", "(b) OPTIMISTIC, best cut-off of the scene itself, ALL VIDEO FRAMES"),
                                ("b", "keyframes", "(b) OPTIMISTIC, best cut-off of the scene itself, HAND-PLACED "
                                                   "FRAMES")):
        print(f"\n{title}: detector alone -> tracker")
        print(f"{'scene':8s} | {'IDF1 %':>11s} | {'IDrec.':>6s} {'IDprec.':>7s} | {'HOTA %':>11s} | {'DetA %':>11s} | {'AssA %':>11s} | "
              f"{'MOTA %':>11s} | {'ID switches':>13s} | {'Frag':>11s} | {'tracks':>13s} | insects")
        for s in SCENES:
            d, t = out[f"{s}/{version}/{sub}/detector"], out[f"{s}/{version}/{sub}/tracker"]
            pc = lambda k: f"{100 * d[k]:4.1f} -> {100 * t[k]:4.1f}"
            print(f"{s:8s} | {pc('idf1')} | {100 * t['idr']:6.1f} {100 * t['idp']:7.1f} | {pc('HOTA')} | {pc('DetA')} | {pc('AssA')} | {pc('mota')} | "
                  f"{int(d['num_switches']):5d} -> {int(t['num_switches']):4d} | {int(d['num_fragmentations']):4d} -> "
                  f"{int(t['num_fragmentations']):4d} | {d['tracks']:5d} -> {t['tracks']:4d} | {t['insects']:4d}")

    print("\nCross-check motmetrics / TrackEval, (a), all frames (IDF1 %, MOTA %, ID switches):")
    for s in SCENES:
        for name in ("detector", "tracker"):
            r = out[f"{s}/a/all/{name}"]
            print(f"   {s} {name:8s}: IDF1 {100 * r['idf1']:5.2f} / {100 * r['te_IDF1']:5.2f}   "
                  f"MOTA {100 * r['mota']:6.2f} / {100 * r['te_MOTA']:6.2f}   IDsw {int(r['num_switches'])} / "
                  f"{r['te_IDSW']}   (LocA {r['LocA']:.2f})")

    print("\nIDF1 = of 100 reference boxes (and boxes of the source), how many are matched to the right insect, with "
          "one track per insect over the whole video.")
    print("HOTA = one number for finding insects (DetA) and keeping them under one ID (AssA). MOTA = 1 - (misses + "
          "false boxes + ID switches) / reference boxes; can be negative.")
    print("IDrec. / IDprec. (tracker) = of 100 reference boxes / of 100 tracker boxes, how many are on the right "
          "insect under its one track; IDF1 combines both.")
    print("ID switches = an insect changes its track; Frag = an insect's matched stretch is broken; tracks = track "
          "IDs that remain after dropping boxes on uncertain annotations; insects = reference insects with a certain "
          "box in these frames.")
    print("detector = every detection its own track (so every new frame of an insect is an ID switch); tracker = "
          "tracking/choose_settings.py tracks. (a) = honest, all settings and cut-offs from the other five scenes; (b) = the scene's own "
          "best cut-off, optimistic for both alike.")


if __name__ == "__main__":
    main()
