"""
Track insects in the RGB image and score the tracks on the labelled RGB frames.

Trackers: rgb (no-zone model), fused (zone model), carried (DVS tracks of tracking/joining.py
carried into RGB by the zone). Every setting is chosen on the other five scenes.

Output: results/tracking/rgb_tracking/ (scores.json, settings.json, tracks/<scene>_<tracker>.npz, images)
Run: python -m thesis.tracking.rgb_tracking [--seed 1|2]
"""

import itertools
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from thesis.tracking import tracker as s19
from thesis.tracking import choose_settings as s20
from thesis.tracking import scores as s24
from thesis.tracking import joining as s25
from thesis.data.dataset import read_frame
from thesis.common.scoring import best_f1, evaluate
from thesis.dvs_detector.score import DVS_W, DVS_H
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import K
from thesis.tracking.tracker import CUTS, TIMES, save
from thesis.tracking.reference_ids import colour
from thesis.tracking.rgb_reference_ids import OUT_DIR as RGB_IDS_DIR, assign, zones

from thesis.common import seeds as sd
OUT_DIR = sd.out("results/tracking/rgb_tracking")
ALL = "results/tracking/rgb_all_frames/rgb_all"
MODELS = {"rgb": "nozone", "fused": "fused"}
NAMES = ("rgb", "fused", "carried")
ROW_H = 6  # timeline: px per reference insect


def split(rows, frames):
    """frame -> rows of that frame, for the given frames (empty array where there are none)."""
    out = {f: np.zeros((0, rows.shape[1])) for f in frames}
    rows = rows[np.isin(rows[:, 0].astype(int), list(frames))]
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    if len(rows):
        u, first = np.unique(rows[:, 0].astype(int), return_index=True)
        out.update(zip(u.tolist(), np.split(rows, first[1:])))
    return out


def rgb_reference(scene):
    """As tracking/scores.py reference(), for the RGB labels: certain = clear ID, ignored = ambiguous or no ID; plus frames, labels."""
    rows = np.load(f"{RGB_IDS_DIR}/rgb_ids/{scene}.npz")["ids"]
    frames = sorted(np.unique(rows[:, 0]).astype(int).tolist())
    certain, ignored = defaultdict(lambda: (np.zeros(0, int), np.zeros((0, 4)))), defaultdict(lambda: np.zeros((0, 4)))
    labels = split(rows, frames)
    for f, r in labels.items():
        ok = r[:, 6] == 0
        certain[f] = (r[ok, 5].astype(int), r[ok, 1:5])
        ignored[f] = r[~ok, 1:5]
    return (certain, ignored, set()), frames, {f: np.c_[r[:, 1:5], np.ones(len(r))] for f, r in labels.items()}


def curve(boxes, labels):
    """Confidence and right/wrong (circle rule) of every box on the labelled frames, and the number of labels."""
    per_frame = split(boxes[:, :6], labels)
    _, per = evaluate({f"x_frame_{f:06d}": p[:, 1:6] for f, p in per_frame.items()},
                      {f"x_frame_{f:06d}": g for f, g in labels.items()})
    conf = np.concatenate([per[s]["circle"]["pred"][:, 4] for s in per])
    hit = np.concatenate([per[s]["circle"]["tp"] for s in per]).astype(bool)
    return conf, hit, sum(len(g) for g in labels.values())


def centre_error(det, labels, cut):
    """Detection centre minus label centre on the labelled frames, as a share of the detection size (tracking/tracker.py)."""
    err = []
    for f, d in split(det[det[:, 5] >= cut], labels).items():
        g = labels[f]
        if not len(d) or not len(g):
            continue
        c = np.c_[(d[:, 1] + d[:, 3]) / 2, (d[:, 2] + d[:, 4]) / 2]
        size = np.sqrt((d[:, 3] - d[:, 1]) * (d[:, 4] - d[:, 2]))
        for x1, y1, x2, y2, _ in g:
            off = c - ((x1 + x2) / 2, (y1 + y2) / 2)
            i = int(np.hypot(*off.T).argmin())
            if np.hypot(*off[i]) <= np.hypot(x2 - x1, y2 - y1) / 2:  # the circle rule of the scoring
                err.extend(off[i] / size[i])
    return np.array(err)


def hyps_of(rows):
    return s24.sources({"t": rows[:, :7]}, {"t": -np.inf})["t"]


def carry(dvs_tracks, det, cut, rect, zone, coef, frames):
    """DVS track IDs carried to the fused RGB detections of the given frames (rows frame, x1..y2, conf, id)."""
    by_frame = split(dvs_tracks, sorted({f + k for f in frames for k in (K, 0)}))
    dets = split(det[det[:, 5] >= cut], frames)
    out = []
    for f in frames:
        recs = defaultdict(list)
        for g in (f + K, f):
            for r in by_frame.get(g, []):
                x1, y1, x2, y2 = (float(np.clip(v, 0, m)) for v, m in zip(r[1:5], (DVS_W, DVS_H, DVS_W, DVS_H)))
                recs[int(r[6])].append(dict(box=(x1, y1, x2 - x1, y2 - y1), c=((x1 + x2) / 2, (y1 + y2) / 2)))
        d = s19.one_per_insect(dets[f]) if len(dets[f]) else dets[f]
        if not len(d) or not recs:
            continue
        ids, _, _ = assign(rect, zone, coef, [(r[1], r[2], r[3] - r[1], r[4] - r[2]) for r in d], recs)
        for r, i in zip(d, ids):
            if i >= 0:
                out.append([f, *r[1:6], i])
    return np.array(out).reshape(-1, 7)


def timeline(scene, accs, ref, frames):
    """One block per tracker, one row per reference insect; x = labelled frames with a clear label, in time order."""
    certain = ref[0]
    fr = [f for f in frames if len(certain[f][0])]
    x_of = {f: i for i, f in enumerate(fr)}
    insects = sorted({int(i) for f in fr for i in certain[f][0]},
                     key=lambda o: min(f for f in fr if o in certain[f][0]))
    y_of = {o: i for i, o in enumerate(insects)}
    width, blocks, lines = 1280, [], [f"{scene}: RGB tracks against the reference insects on the labelled RGB frames. "
                                      f"One row per insect ({len(insects)}), in order of first appearance."]
    for name, acc in accs:
        img = np.full((ROW_H * len(insects) + 4, width, 3), 40, np.uint8)
        ev = acc.mot_events.reset_index()
        ev = ev[ev.Type.isin(["MATCH", "SWITCH", "MISS"])]
        for f, o, h, t in zip(ev.FrameId, ev.OId, ev.HId, ev.Type):
            x = int(x_of[int(f)] * width / len(fr))
            y = ROW_H * y_of[int(o)] + 2
            cv2.line(img, (x, y), (x, y + ROW_H - 2), (90, 90, 90) if t == "MISS" else colour(int(h)), 3)
        head = np.zeros((24, width, 3), np.uint8)
        cv2.putText(head, f"{name}: {int((ev.Type == 'SWITCH').sum())} ID switches", (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        blocks += [head, img]
    lines += [f"x = the {len(fr)} labelled frames with a clear label, in time order (the gaps between them are left "
              "out; labelled frames come in short bursts).",
              "Blocks from top: rgb (RGB only), fused (fused detector), carried (DVS tracks carried into RGB).",
              "Colour = the track ID that holds the insect in that frame (colours can repeat); grey = no box on the "
              "insect (miss).",
              "One colour per row = good; a colour change inside a row = ID switch."]
    save(f"{OUT_DIR}/{scene}_timeline.jpg", np.vstack(blocks), lines)


def tracks_image(scene, f, ref_rows, hyps):
    panels = []
    for name in NAMES:
        img = read_frame(scene, "rgb", f)
        for x1, y1, x2, y2, rid, outcome in ref_rows[ref_rows[:, 0] == f][:, [1, 2, 3, 4, 5, 6]]:
            cv2.rectangle(img, (int(x1) - 14, int(y1) - 14), (int(x2) + 14, int(y2) + 14), (255, 255, 255), 1)
            tag = f"ref {int(rid)}" if outcome == 0 else "ignored"
            cv2.putText(img, tag, (int(x1) - 14, int(y2) + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                        cv2.LINE_AA)
        ids, boxes = hyps[name][f]
        for i, (x1, y1, x2, y2) in zip(ids, boxes):
            col = colour(int(i))
            cv2.rectangle(img, (int(x1) - 8, int(y1) - 8), (int(x2) + 8, int(y2) + 8), col, 2)
            cv2.putText(img, str(int(i)), (int(x2) + 12, int(y1)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        img = cv2.resize(img, (1280, 800))
        cv2.putText(img, name, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(img)
    save(f"{OUT_DIR}/{scene}_tracks.jpg", np.vstack(panels),
         [f"{scene}: RGB frame {f} (the labelled frame with most labels). Panels from top: rgb (RGB only), fused, "
          "carried (DVS tracks into RGB).",
          "White box (drawn 14 px larger) = my label with its reference insect ('ignored' = no clear ID). Coloured "
          "box (8 px larger) = track box, number = track ID.",
          "Track IDs of different panels are unrelated. Cut-off (a), after stitching. Image scaled from 1920 x 1200 "
          "to 1280 x 800."])


def chain(name, det, labels, refs, frames, times):
    """Start cut-off, centre error, settings, track cut-off and stitching for one model, every choice on the other five scenes."""
    curves = {s: curve(det[s], labels[s]) for s in SCENES}
    start = {s: s24.pooled_f1_cut([curves[o] for o in SCENES if o != s]) for s in SCENES}
    err = {s: centre_error(det[s], labels[s], start[s]) for s in SCENES}
    noise = {s: s19.robust_std(np.concatenate([err[o] for o in SCENES if o != s])) for s in SCENES}

    combos = [dict(zip(s20.GRID, v)) for v in itertools.product(*s20.GRID.values())]
    f1 = np.array([[best_f1(*curve(s20.run(det[s], times[s], start[s], noise[s], c)[:, :6], labels[s]))[0]
                    for s in SCENES] for c in combos])
    chosen = {s: combos[int(np.delete(f1, j, axis=1).mean(1).argmax())] for j, s in enumerate(SCENES)}
    tracks = {s: s20.run(det[s], times[s], start[s], noise[s], chosen[s]) for s in SCENES}

    tcurves = {s: curve(tracks[s][:, :6], labels[s]) for s in SCENES}
    cut = {"a": {s: s24.pooled_f1_cut([tcurves[o] for o in SCENES if o != s]) for s in SCENES},
           "b": {s: best_f1(*tcurves[s])[1] for s in SCENES}}
    base = {(v, s): tracks[s][tracks[s][:, 5] >= cut[v][s]] for v in cut for s in SCENES}

    st_combos = [dict(MAX_GAP=0.0, DIST=0.0)] + [dict(zip(s25.GRID, v)) for v in itertools.product(*s25.GRID.values())]
    idf1 = np.array([[s24.evaluate(refs[s], hyps_of(s25.stitch(base[("a", s)], times[s], c["MAX_GAP"], c["DIST"])[0]),
                                   frames[s])[0]["idf1"] for s in SCENES] for c in st_combos])
    stitch = {s: st_combos[int(np.delete(idf1, j, axis=1).mean(1).argmax())] for j, s in enumerate(SCENES)}
    out = {(v, s): (base[(v, s)], s25.stitch(base[(v, s)], times[s], stitch[s]["MAX_GAP"], stitch[s]["DIST"])[0])
           for v, s in base}
    settings = {s: dict(start_cut=start[s], centre_error=noise[s], tracker=chosen[s], track_cut_a=cut["a"][s],
                        track_cut_b=cut["b"][s], stitching=stitch[s]) for s in SCENES}
    print(f"\n{name}: chosen on the other five scenes")
    for s in SCENES:
        c, st = chosen[s], stitch[s]
        print(f"   {s}: start {start[s]:.3f}, centre error {noise[s]:.3f}, continue {c['CONTINUE']:g} x start, "
              f"min {c['MIN_HITS']} detections, gap {1000 * c['MAX_GAP']:.0f} ms, drift {c['DRIFT']:g} | track cut "
              f"(a) {cut['a'][s]:.3f} (b) {cut['b'][s]:.3f} | stitching " +
              ("none" if st["MAX_GAP"] == 0 else f"gap {st['MAX_GAP']:g} s, {st['DIST']:g} box sizes"), flush=True)
    return out, settings, start


def main():
    os.makedirs(f"{OUT_DIR}/tracks", exist_ok=True)
    times, cuts = np.load(TIMES), json.load(open(CUTS))
    refs, frames, labels = {}, {}, {}
    for s in SCENES:
        refs[s], frames[s], labels[s] = rgb_reference(s)
    det = {n: {s: np.load(sd.rgb_all(s, m))["det"] for s in SCENES} for n, m in MODELS.items()}
    print("Labelled RGB frames scored / labels / labels with a clear ID: " +
          ", ".join(f"{s} {len(frames[s])}/{sum(len(g) for g in labels[s].values())}/"
                    f"{sum(len(refs[s][0][f][0]) for f in frames[s])}" for s in SCENES))

    tr, settings, start = {}, {}, {}
    for name in ("rgb", "fused"):
        tr[name], settings[name], start[name] = chain(name, det[name], labels, refs, frames, times)

    # carried: the tracking/joining.py DVS tracks, (a) as saved there, (b) stitched again from the tracking/choose_settings.py tracks at cut-off (b)
    zs, rect, _ = zones(cuts)
    cut24 = json.load(open(f"{s24.OUT_DIR}/cutoffs.json"))
    st25 = json.load(open(f"{s25.OUT_DIR}/scores.json"))
    dvs = {}
    for s in SCENES:
        dvs[("a", s)] = np.load(f"{s25.OUT_DIR}/tracks/{s}.npz")["tracks"]
        t20 = np.load(f"{s24.TRACKS}/{s}.npz")["tracks"]
        st = st25[f"{s}/b/all"]["settings"]
        dvs[("b", s)] = s25.stitch(t20[t20[:, 5] >= cut24["b"][s]["tracker"]], times[s], st["MAX_GAP"], st["DIST"])[0]
    det_b = {s: best_f1(*curve(det["fused"][s], labels[s]))[1] for s in SCENES}
    tr["carried"] = {}
    for v in ("a", "b"):
        for s in SCENES:
            c = start["fused"][s] if v == "a" else det_b[s]
            tr["carried"][(v, s)] = (None, carry(dvs[(v, s)], det["fused"][s], c, rect, *zs[s], frames[s]))
    settings["carried"] = {s: dict(detector_cut_a=start["fused"][s], detector_cut_b=det_b[s], zone_weight=0.2)
                           for s in SCENES}
    json.dump(settings, open(f"{OUT_DIR}/settings.json", "w"), indent=1, default=float)

    out, accs = {}, defaultdict(list)
    for s in SCENES:
        for v in ("a", "b"):
            for name in NAMES:
                before, after = tr[name][(v, s)]
                res, acc = s24.evaluate(refs[s], hyps_of(after), frames[s])
                out[f"{s}/{v}/{name}"] = res
                if before is not None:
                    out[f"{s}/{v}/{name}_unstitched"] = s24.evaluate(refs[s], hyps_of(before), frames[s])[0]
                if v == "a":
                    accs[s].append((name, acc))
                    np.savez_compressed(f"{OUT_DIR}/tracks/{s}_{name}.npz", tracks=after[:, :7])
            out[f"{s}/{v}/dvs"] = s24.evaluate(s24.reference(s), hyps_of(dvs[(v, s)]), frames[s])[0]
        timeline(s, accs[s], refs[s], frames[s])
        ref_rows = np.load(f"{RGB_IDS_DIR}/rgb_ids/{s}.npz")["ids"]
        f = int(np.bincount(ref_rows[:, 0].astype(int)).argmax())
        tracks_image(s, f, ref_rows, {n: hyps_of(tr[n][("a", s)][1]) for n in NAMES})
    json.dump(out, open(f"{OUT_DIR}/scores.json", "w"), indent=1, default=float)

    print("\n(a) MAIN, every cut-off and setting from the other five scenes; labelled RGB frames")
    print(f"{'scene':8s} {'tracker':8s} | {'IDF1 %':>13s} | {'IDrec':>5s} {'IDprec':>6s} | {'HOTA':>5s} {'DetA':>5s} "
          f"{'AssA':>5s} | {'MOTA':>6s} | {'found':>5s} {'right':>5s} | {'IDsw':>4s} {'Frag':>4s} | {'tracks':>6s} "
          f"{'insects':>7s}")
    for s in SCENES:
        for name in (*NAMES, "dvs"):
            r = out[f"{s}/a/{name}"]
            u = out.get(f"{s}/a/{name}_unstitched")
            idf1 = (f"{100 * u['idf1']:4.1f} -> " if u else " " * 8) + f"{100 * r['idf1']:4.1f}"
            print(f"{s:8s} {name:8s} | {idf1:>13s} | {100 * r['idr']:5.1f} {100 * r['idp']:6.1f} | "
                  f"{100 * r['HOTA']:5.1f} {100 * r['DetA']:5.1f} {100 * r['AssA']:5.1f} | {100 * r['mota']:6.1f} | "
                  f"{100 * r['recall']:5.1f} {100 * r['precision']:5.1f} | {int(r['num_switches']):4d} "
                  f"{int(r['num_fragmentations']):4d} | {r['tracks']:6d} {r['insects']:7d}")
        print()
    print("mean over the six scenes (a):")
    for name in (*NAMES, "dvs"):
        m = lambda k: 100 * np.mean([out[f"{s}/a/{name}"][k] for s in SCENES])
        print(f"   {name:8s}: IDF1 {m('idf1'):5.1f}, HOTA {m('HOTA'):5.1f}, AssA {m('AssA'):5.1f}, found {m('recall'):5.1f}, "
              f"right {m('precision'):5.1f}")

    print("\n(b) OPTIMISTIC, cut-offs = the scene's own best F1: IDF1 % / HOTA %")
    print(f"{'scene':8s} | " + " | ".join(f"{n:>11s}" for n in (*NAMES, "dvs")))
    for s in SCENES:
        print(f"{s:8s} | " + " | ".join(f"{100 * out[f'{s}/b/{n}']['idf1']:5.1f} {100 * out[f'{s}/b/{n}']['HOTA']:5.1f}"
                                        for n in (*NAMES, "dvs")))

    print("\nrgb = RGB-only detector + tracker; fused = fused detector + the same tracker; carried = DVS tracks of "
          "tracking/joining.py carried into RGB by the zone; dvs = the tracking/joining.py DVS tracks scored in the DVS image (tracking/reference_ids.py "
          "reference) on the same frame numbers, for orientation.")
    print("IDF1 = of 100 boxes (labels and track boxes), how many are on the right insect under its one track; "
          "'x -> y' = before -> after stitching. IDrec / IDprec = the same counted on the labels / on the track boxes.")
    print("HOTA = one number for finding insects (DetA) and keeping them under one ID (AssA). found / right = of 100 "
          "labels, how many got a track box / of 100 track boxes, how many are on a label.")
    print("IDsw = ID switches, Frag = an insect's matched stretch broken, both counted between labelled frames only. "
          "tracks = track IDs on these frames, insects = reference insects with a clear label.")
    print("Only labelled frames count: what a tracker does between them is not seen, except through the IDs it "
          "carries across.")


if __name__ == "__main__":
    main()
