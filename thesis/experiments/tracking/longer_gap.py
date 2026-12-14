"""
Longer tracker gap (1, 2, 4 s) instead of joining: scores and what a track takes up after a long wait.

Output: results/experiments/tracking/longer_gap/results.json
Run: python -m thesis.experiments.tracking.longer_gap
"""

import ast
import json
import os
import re
from collections import Counter

import numpy as np

from thesis.tracking import tracker as s19
from thesis.tracking import scores as s24
from thesis.tracking import joining as s25
from thesis.zones.final_zones import SCENES
from thesis.zones.detector_zones import detections

OUT_DIR = "results/experiments/tracking/longer_gap"
GAPS = [1.0, 2.0, 4.0]
JOIN = dict(MAX_GAP=4.0)  # tracking/joining.py log: gap up to 4 s in every scene; DIST per scene below


def chosen_settings():
    """tracking/choose_settings.py settings and tracking/joining.py join distance per scene, read from the logs."""
    s20, s25d = {}, {}
    for line in open("results/tracking/choose_settings_log.txt"):
        m = re.match(r"\s+(\S+): (\{.*\})\s+\(", line)
        if m and m.group(1) in SCENES:
            s20[m.group(1)] = ast.literal_eval(m.group(2))
    for line in open("results/tracking/joining_log.txt"):
        m = re.match(r"\s+(\S+): gap up to ([\d.]+) s, within ([\d.]+) box sizes", line)
        if m:
            assert float(m.group(2)) == JOIN["MAX_GAP"]
            s25d[m.group(1)] = float(m.group(3))
    return s20, s25d


def on_insect(certain, row):
    g_ids, g_boxes = certain[int(row[0])]
    if not len(g_ids):
        return None
    d = s24.circle_dist(g_boxes, row[None, 1:5])[:, 0]
    return int(g_ids[np.nanargmin(d)]) if np.isfinite(d).any() else None


def verdict(certain, before, after):
    a, b = on_insect(certain, before), on_insect(certain, after)
    if a is None:
        return "unknown"
    return "false" if b is None else "same" if a == b else "other"


def takeups(tracks, times, certain, min_wait):
    out = Counter()
    for i in np.unique(tracks[:, 6]):
        k = tracks[(tracks[:, 6] == i) & (tracks[:, 7] == 1)]
        k = k[np.argsort(k[:, 0])]
        t = times[k[:, 0].astype(int)]
        for j in np.nonzero(np.diff(t) > min_wait + 1e-9)[0]:
            out[verdict(certain, k[j], k[j + 1])] += 1
    return out


def join_takeups(tr0, joins, certain):
    out = Counter()
    for a, b in joins:
        A = tr0[(tr0[:, 6] == a) & (tr0[:, 7] == 1)]
        B = tr0[(tr0[:, 6] == b) & (tr0[:, 7] == 1)]
        out[verdict(certain, A[np.argmax(A[:, 0])], B[np.argmin(B[:, 0])])] += 1
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    times, cuts = np.load(s19.TIMES), json.load(open(s19.CUTS))
    cut_a = json.load(open(f"{s24.OUT_DIR}/cutoffs.json"))["a"]
    s20, dist = chosen_settings()
    det = {s: detections(s) for s in SCENES}
    err = {s: s19.centre_error(s, det[s][0], cuts[s]["confidence_cutoff"]) for s in SCENES}
    noise = {s: s19.robust_std(np.concatenate([err[o] for o in SCENES if o != s])) for s in SCENES}

    res = {}
    print("IDF1 / IDprec in %, ID switches, tracks; take-ups after a wait longer than the tracking/choose_settings.py gap: "
          "same / other / false / unknown")
    for s in SCENES:
        ref = s24.reference(s)
        frames = range(int(det[s][1]))
        st = s20[s]
        start = cuts[s]["confidence_cutoff"]
        runs = {}
        for gap in [st["MAX_GAP"]] + GAPS:
            tr = s19.track(det[s][0], times[s], start, st["CONTINUE"] * start, noise[s], min_hits=st["MIN_HITS"],
                           max_gap=gap, drift=st["DRIFT"])[0]
            tr = tr[tr[:, 5] >= cut_a[s]["tracker"]]
            runs[f"tracker gap {gap:g} s"] = (tr, takeups(tr, times[s], ref[0], st["MAX_GAP"]))
        base = runs[f"tracker gap {st['MAX_GAP']:g} s"][0]
        stitched, joins = s25.stitch(base, times[s], JOIN["MAX_GAP"], dist[s])
        runs[f"gap {st['MAX_GAP']:g} s + joining"] = (stitched[:, :9], join_takeups(base, joins, ref[0]))
        res[s] = {}
        print(f"\n{s} (tracking/choose_settings.py gap {st['MAX_GAP']:g} s, joining within {dist[s]:g} box sizes)")
        for name, (tr, tk) in runs.items():
            r = s24.evaluate(ref, s25.as_hyps(tr), frames)[0]
            res[s][name] = dict(idf1=r["idf1"], idp=r["idp"], idr=r["idr"], switches=int(r["num_switches"]),
                                tracks=int(r["tracks"]), takeups=dict(tk))
            print(f"  {name:22s} | IDF1 {100 * r['idf1']:5.1f}  IDprec {100 * r['idp']:5.1f}  IDsw {int(r['num_switches']):4d}"
                  f"  tracks {int(r['tracks']):4d} | take-ups {tk['same']:4d} {tk['other']:4d} {tk['false']:4d} "
                  f"{tk['unknown']:4d}", flush=True)

    print("\nSum over the six scenes, take-ups after a long wait: same / other / false / unknown, "
          "and the share of 'other' + 'false' among those with a known start")
    for name in ["tracker gap 1 s", "tracker gap 2 s", "tracker gap 4 s", "joining"]:
        tot = Counter()
        for s in SCENES:
            key = next(k for k in res[s] if (k.endswith(name) if name == "joining" else k == name))
            tot.update(res[s][key]["takeups"])
        known = tot["same"] + tot["other"] + tot["false"]
        print(f"  {name:16s} {tot['same']:5d} {tot['other']:5d} {tot['false']:5d} {tot['unknown']:5d} | "
              f"wrong {100 * (tot['other'] + tot['false']) / max(known, 1):5.1f} %")
    for name in ["tracker gap 1 s", "tracker gap 2 s", "tracker gap 4 s", "joining"]:
        vals = [res[s][next(k for k in res[s] if (k.endswith(name) if name == "joining" else k == name))]["idf1"]
                for s in SCENES]
        print(f"  mean IDF1 {name:16s} {100 * np.mean(vals):5.1f}")
    base_idf1 = [res[s][f"tracker gap {s20[s]['MAX_GAP']:g} s"]["idf1"] for s in SCENES]
    print(f"  mean IDF1 {'tracking/choose_settings.py gap':16s} {100 * np.mean(base_idf1):5.1f}")
    json.dump(res, open(f"{OUT_DIR}/results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
