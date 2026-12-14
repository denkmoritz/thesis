"""
Why motmetrics and TrackEval give different MOTA / ID switches in three tracker cases.

Rebuilds both matchings frame by frame on the input of tracking/scores.py and classifies each
differing frame as tie, continuity or other.

Output: results/experiments/tracking/motmetrics_vs_trackeval/<scene>_s<k>.json
Run: python -m thesis.experiments.tracking.motmetrics_vs_trackeval
"""

import json
import os
import subprocess
import sys

CASES = [(1, "1_l-l-l"), (1, "6_h-h-h"), (2, "1_l-l-l")]
OUT_DIR = "results/experiments/tracking/motmetrics_vs_trackeval"


def trackeval_matches(te):
    """Per timestep dict gt index -> tracker index, as trackeval CLEAR matches; also its IDSW count."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    eps = np.finfo("float").eps
    prev_tracker_id = np.full(te["num_gt_ids"], np.nan)
    prev_timestep_tracker_id = np.full(te["num_gt_ids"], np.nan)
    out, idsw = [], 0
    for gt_t, tr_t, sim in zip(te["gt_ids"], te["tracker_ids"], te["similarity_scores"]):
        if len(gt_t) == 0 or len(tr_t) == 0:
            out.append({})
            continue
        score = 1000 * (tr_t[None, :] == prev_timestep_tracker_id[gt_t[:, None]]) + sim
        score[sim < 0.5 - eps] = 0
        r, c = linear_sum_assignment(-score)
        keep = score[r, c] > eps
        r, c = r[keep], c[keep]
        mg, mt = gt_t[r], tr_t[c]
        prev = prev_tracker_id[mg]
        idsw += int(np.sum(~np.isnan(prev) & (mt != prev)))
        prev_tracker_id[mg] = mt
        prev_timestep_tracker_id[:] = np.nan
        prev_timestep_tracker_id[mg] = mt
        out.append(dict(zip(mg.tolist(), mt.tolist())))
    return out, idsw


def one_case(seed, scene):
    """Run inside a process whose TRACK_SEED is set (seed_cfg reads it at import)."""
    import numpy as np
    from thesis.tracking import scores as s24
    from thesis.zones.detector_zones import detections

    cut = json.load(open(f"{s24.OUT_DIR}/cutoffs.json"))["a"][scene]
    ref = s24.reference(scene)
    hyps = s24.sources(s24.raw(scene), cut)["tracker"]
    frames = list(range(int(detections(scene)[1])))
    res, acc = s24.evaluate(ref, hyps, frames)

    # the TrackEval input exactly as evaluate() builds it (IDs renumbered 0..n-1)
    certain, uncertain, _ = ref
    g_all, h_all, sims, inside_n, h_raw, shared = [], [], [], [], [], []
    for f in frames:
        g_ids, g_boxes = certain[f]
        h_ids, h_boxes = s24.drop_uncertain(hyps[f], uncertain[f])
        d = s24.circle_dist(g_boxes, h_boxes)
        g_all.append(g_ids)
        h_all.append(h_ids)
        sims.append((~np.isnan(d)).astype(float))
        inside_n.append(dict(zip(g_ids.tolist(), (~np.isnan(d)).sum(1).tolist())))
        shared.append({int(h) for h, n in zip(h_ids, (~np.isnan(d)).sum(0)) if n >= 2})
        h_raw.append(len(h_ids))
    ug, uh = np.unique(np.concatenate(g_all)), np.unique(np.concatenate(h_all))
    te = dict(gt_ids=[np.searchsorted(ug, x).astype(int) for x in g_all],
              tracker_ids=[np.searchsorted(uh, x).astype(int) for x in h_all],
              similarity_scores=sims, num_gt_ids=len(ug))
    te_match, te_idsw = trackeval_matches(te)
    assert te_idsw == res["te_IDSW"], (te_idsw, res["te_IDSW"])

    # motmetrics matches per frame: object ID -> hypothesis ID
    ev = acc.mot_events.reset_index()
    ev = ev[ev.Type.isin(["MATCH", "SWITCH"])]
    mm_match = {f: {} for f in frames}
    for f, o, h in zip(ev.FrameId, ev.OId, ev.HId):
        mm_match[int(f)][int(o)] = int(h)
    mm_idsw = int(res["num_switches"])

    diffs, kinds = [], {"tie": 0, "continuity": 0, "other": 0}
    for k, f in enumerate(frames):
        te_f = {int(ug[g]): int(uh[t]) for g, t in te_match[k].items()}
        for o in sorted(set(mm_match[f]) | set(te_f)):
            a, b = mm_match[f].get(o), te_f.get(o)
            if a == b:
                continue
            gap = k > 0 and (len(g_all[k - 1]) == 0 or h_raw[k - 1] == 0)
            box_tie = bool({a, b} & shared[k])
            kind = "tie" if inside_n[k].get(o, 0) >= 2 or box_tie else "continuity" if gap else "other"
            kinds[kind] += 1
            diffs.append(dict(frame=f, insect=o, motmetrics=a, trackeval=b, boxes_in_circle=inside_n[k].get(o, 0),
                              kind=kind))
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(diffs, open(f"{OUT_DIR}/{scene}_s{seed}.json", "w"), indent=1)
    ties = sum(1 for k in range(len(frames)) for o, n in inside_n[k].items() if n >= 2)
    print(f"seed {seed} {scene}: IDsw motmetrics {mm_idsw} / TrackEval {te_idsw}; "
          f"frames x insects with >= 2 track boxes in the circle: {ties}; differing matches: {len(diffs)} "
          f"(tie {kinds['tie']}, continuity {kinds['continuity']}, other {kinds['other']})", flush=True)
    for d in diffs[:15]:
        print(f"   frame {d['frame']:6d} insect {d['insect']:3d}: motmetrics -> {d['motmetrics']}, "
              f"TrackEval -> {d['trackeval']}, boxes in circle {d['boxes_in_circle']}  [{d['kind']}]")
    if len(diffs) > 15:
        print(f"   ... {len(diffs) - 15} more in {OUT_DIR}/{scene}_s{seed}.json")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        one_case(int(sys.argv[1]), sys.argv[2])
    else:
        for seed, scene in CASES:
            env = dict(os.environ, TRACK_SEED=str(seed))
            subprocess.run([sys.executable, __file__, str(seed), scene], env=env, check=True)
