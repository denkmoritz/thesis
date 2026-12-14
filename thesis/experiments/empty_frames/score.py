"""
Score the fused RGB detectors with the empty frames added (AP, seed rule, false alarms per empty frame).

Output: results/experiments/empty_frames/score/scores.json
Run: python -m thesis.experiments.empty_frames.score
"""

import json
import os

import numpy as np

from thesis.common.scoring import load_dir, evaluate
from thesis.zones.final_zones import SCENES
from thesis.fused_detector.score_zone_sources import GT, IGNORE
from thesis.config import WORK

EMPTY_GT = f"{WORK}/dataset_empty/zero/labels/all"
RUNS = {"nozone": ("results/runs/m3/m3_{s}_nozone{k}/labels", "m3_{s}_nozone{k}"),
        "A human": ("results/runs/m3/m3_{s}_A{k}/labels", "m3_{s}_A{k}"),
        "B human": ("results/runs/m3/m3_{s}_B2{k}/labels", "m3_{s}_B2{k}"),
        "A v8l": ("results/runs/m3v8/m3v8_{s}_A{k}/labels", "m3v8_{s}_A{k}"),
        "B v8l": ("results/runs/m3v8/m3v8_{s}_B2{k}/labels", "m3v8_{s}_B2{k}")}
EMPTY_DIR = "results/runs/empty/empty_{run}/labels"
SEEDS = ["", "_s1", "_s2"]
OUT_DIR = "results/experiments/empty_frames/score"


def main():
    gts = load_dir(GT)
    empty_gt = load_dir(EMPTY_GT)
    res = {}
    for s in SCENES:
        gt = {k: b for k, b in gts.items() if k.startswith(s + "_frame_")}
        eg = {k: np.zeros((0, 5)) for k in empty_gt if k.startswith(s + "_frame_")}
        assert not set(gt) & set(eg), f"{s}: an empty frame is also a labelled frame"
        for name, (lab_dir, run) in RUNS.items():
            rows = []
            for k in SEEDS:
                pred = {x: b for x, b in load_dir(lab_dir.format(s=s, k=k)).items() if x in gt}
                edir = EMPTY_DIR.format(run=run.format(s=s, k=k))
                if not os.path.isdir(edir):
                    raise SystemExit(f"missing {edir} -- rsync the test_empty_frames.slurm results first")
                epred = {x: b for x, b in load_dir(edir).items() if x in eg}
                only = evaluate(pred, gt, IGNORE)[0]["all"]
                both = evaluate({**pred, **epred}, {**gt, **eg}, IGNORE)[0]["all"]
                thr = only["thr_best"]
                n_alarm = [int(np.sum(epred.get(x, np.zeros((0, 5)))[:, 4] >= thr)) for x in eg]
                rows.append(dict(ap_labelled=only["ap_circle"], ap_with_empty=both["ap_circle"],
                                 cutoff=float(thr), frames_with_alarm=float(np.mean(np.array(n_alarm) > 0)),
                                 alarms_per_frame=float(np.mean(n_alarm)), empty_frames=len(eg)))
            res[(s, name)] = rows

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/scores.json", "w") as f:
        json.dump([{"scene": s, "run": n, "seeds": v} for (s, n), v in res.items()], f, indent=1)

    zoned = [n for n in RUNS if n != "nozone"]
    for key, title in (("ap_labelled", "AP, labelled frames only"), ("ap_with_empty", "AP with the empty frames")):
        print(f"\n{title} (circle rule, mean over 3 seeds; '*' = worst zone seed above best no-zone seed)")
        print(f"{'scene':8s} " + " ".join(f"{n:>9s}" for n in RUNS))
        passed = dict.fromkeys(zoned, 0)
        for s in SCENES:
            v = {n: np.array([r[key] for r in res[(s, n)]]) for n in RUNS}
            cells = [f"{v['nozone'].mean():.3f} "]
            for n in zoned:
                ok = v[n].min() > v["nozone"].max()
                passed[n] += ok
                cells.append(f"{v[n].mean():.3f}{'*' if ok else ' '}")
            print(f"{s:8s} " + " ".join(c.rjust(9) for c in cells))
        means = {n: np.mean([r[key] for s in SCENES for r in res[(s, n)]]) for n in RUNS}
        print(f"{'mean':8s} " + " ".join(f"{means[n]:.3f} ".rjust(9) for n in RUNS))
        print("scenes passing: " + ", ".join(f"{n} {passed[n]}/6" for n in zoned))

    print("\nfalse alarms on empty frames at the best-F1 cut-off of the labelled frames "
          "(share of frames with an alarm / alarms per frame, mean over 3 seeds)")
    print(f"{'scene':8s} " + " ".join(f"{n:>13s}" for n in RUNS))
    for s in SCENES:
        print(f"{s:8s} " + " ".join(
            f"{np.mean([r['frames_with_alarm'] for r in res[(s, n)]]):4.0%} / "
            f"{np.mean([r['alarms_per_frame'] for r in res[(s, n)]]):4.2f}".rjust(13) for n in RUNS))
    print(f"\nwrote {OUT_DIR}/scores.json")


if __name__ == "__main__":
    main()
