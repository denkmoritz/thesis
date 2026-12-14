"""
How good does the DVS detector have to be before the zone helps (degradation curve)?

The human DVS annotation is made worse step by step (missed boxes, false boxes, both) and
pushed through the final zones and the detector without training (zones/final_zones.py);
compared with our DVS detector, the human annotation and motion only.

Output: results/experiments/dvs_detector/degradation/
Run: python -m thesis.experiments.dvs_detector.degradation              (all versions -> results.json)
     python -m thesis.experiments.dvs_detector.degradation plot         (figure)
     python -m thesis.experiments.dvs_detector.degradation detectors    (YOLOv7 / YOLOv8l / YOLO11l)
     add "summary" to print the table again
"""

import csv
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

OUT_DIR = "results/experiments/dvs_detector/degradation"
MISS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FALSE = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
DET_CUTS = [0.05, 0.10, None, 0.40]  # None = the F2 cut-off of zones/detector_zones.py
SEEDS = [0, 1, 2]
N_FRAME_PEAKS = 10


def uncertain_boxes(scene):
    from thesis.data.dataset import DATA_DIR
    out = defaultdict(list)
    with open(f"{DATA_DIR}/{scene}_annotation.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["confidence"] != "certain":
                x, y, w, h = (float(r[k]) for k in ("left", "top", "width", "height"))
                out[int(r["frame_index"])].append((x, y, x + w, y + h))
    return out


def variants(scene, frames, human, det_recs, f2_cut, rng_id):
    """name -> (kind, level, seed, {DVS frame: [records]}), all on the DVS frames f-1 of the labelled RGB frames."""
    import numpy as np
    from thesis.zones.row_offset import K
    from thesis.dvs_detector.score import DVS_W, DVS_H

    dvs_frames = [f + K for f in frames]
    true = {d: human.get(d, []) for d in dvs_frames}
    n_true = sum(len(v) for v in true.values())
    sizes = np.array([r["box"][2:] for v in true.values() for r in v])

    def fakes(rng, n):
        out = defaultdict(list)
        for i, j in zip(rng.integers(len(dvs_frames), size=n), rng.integers(len(sizes), size=n)):
            w, h = sizes[j]
            x, y = rng.uniform(0, DVS_W - w), rng.uniform(0, DVS_H - h)
            out[dvs_frames[i]].append(dict(box=(x, y, w, h), c=(x + w / 2, y + h / 2), key=False))
        return out

    def degrade(rng, keep, precision):
        kept = {d: [r for r in v if rng.random() < keep] for d, v in true.items()}
        n_kept = sum(len(v) for v in kept.values())
        extra = fakes(rng, int(round(n_kept * (1 / precision - 1))))
        return {d: kept[d] + extra.get(d, []) for d in dvs_frames}

    out = {"human": ("human", 0.0, 0, true)}
    for c in DET_CUTS:
        cut = f2_cut if c is None else c
        name = f"detector {cut:.2f}" + (" (F2)" if c is None else "")
        out[name] = ("detector F2" if c is None else "detector", 0.0 if c is None else cut, 0, {d: [r for r in det_recs.get(d, []) if r["conf"] >= cut]
                                          for d in dvs_frames})
    for seed in SEEDS:
        for p in MISS:
            out[f"miss {p:.1f} s{seed}"] = ("miss", p, seed, degrade(np.random.default_rng([rng_id, 1, seed, int(p * 100)]),
                                                                     1 - p, 1.0))
        for q in FALSE:
            out[f"false {q:.1f} s{seed}"] = ("false", q, seed,
                                             degrade(np.random.default_rng([rng_id, 2, seed, int(q * 100)]), 1.0, q))
    return out, n_true


def dvs_scores(recs, scene, dvs_frames, human, uncertain):
    """precision, recall, F1 of a version's DVS boxes against the certain human boxes (circle rule)."""
    import numpy as np
    from thesis.common.scoring import evaluate

    gts, preds = {}, {}
    for d in dvs_frames:
        stem = f"{scene}_dvs_{d:06d}"
        gts[stem] = np.array([[*r["box"][:2], r["box"][0] + r["box"][2], r["box"][1] + r["box"][3], 1.0]
                              for r in human.get(d, [])]).reshape(-1, 5)
        p = np.array([[*r["box"][:2], r["box"][0] + r["box"][2], r["box"][1] + r["box"][3], 1.0]
                      for r in recs.get(d, [])]).reshape(-1, 5)
        if uncertain.get(d) and len(p):
            c, u = np.c_[(p[:, 0] + p[:, 2]) / 2, (p[:, 1] + p[:, 3]) / 2], np.array(uncertain[d])
            p = p[~((c[:, None, 0] >= u[None, :, 0]) & (c[:, None, 0] <= u[None, :, 2]) &
                    (c[:, None, 1] >= u[None, :, 1]) & (c[:, None, 1] <= u[None, :, 3])).any(1)]
        preds[stem] = p
    a = evaluate(preds, gts, conf_fixed=0.0)[0]["all"]
    return a["p"], a["r"], a["f1"]


def run_scene(scene, sources=None):
    """sources: None = degradation curve; else {(model, seed): (npz path, cut-off)} = detector comparison."""
    import numpy as np
    from thesis.data.dataset import RGB_W, RGB_H, load_rgb
    from thesis.zones.rectification import load_dvs, setup
    from thesis.zones.row_offset import K
    from thesis.zones.zone import Zone, raw_to_rect
    from thesis.common.scoring import load_dir
    from thesis.dvs_detector.score import DVS_W, DVS_H
    from thesis.zones.final_zones import (SCENES, CORR, Z_NEAR, NEG_SHARE_MAX, DISP_MARGIN, scene_stats,
                                             sigma_from)
    from thesis.zones.detector_zones import detections, records
    from thesis.fused_detector.score_zone_sources import GT

    # zone of zones/final_zones.py for this scene
    rect = setup()
    corr = json.load(open(CORR))
    optics = rect["KR"][1, 1] / np.load("results/calibration/stereo_calibration.npz")["KL"][1, 1]
    data = {s: (load_dvs(s), load_rgb(s)) for s in SCENES}
    stats = {s: scene_stats(rect, *data[s], np.array(corr[s]["coef_rect_px"])) for s in SCENES}
    others = [s for s in SCENES if s != scene]
    zone = Zone(rect, *sigma_from(np.concatenate([stats[s][0] for s in others]),
                                  np.concatenate([stats[s][1] for s in others])), optics)
    ratio = float(np.median(np.concatenate([stats[s][2] for s in others])))
    if corr[scene]["negative_disparity_share"] > NEG_SHARE_MAX:
        p5, _, p95 = corr[scene]["disparity_p5_p50_p95"]
        zone.d_lo, zone.d_hi = p5 - DISP_MARGIN, p95 + DISP_MARGIN
    else:
        zone.d_lo, zone.d_hi = 0.0, rect["fB_mm"] / Z_NEAR
    coef = np.array(corr[scene]["coef_rect_px"])
    fy, fx = np.mgrid[0:RGB_H, 0:RGB_W]
    grid = raw_to_rect(rect, np.c_[fx.ravel(), fy.ravel()])

    gts_all = load_dir(GT)
    gt = {k: b for k, b in gts_all.items() if k.startswith(scene + "_frame_")}
    frames = sorted(int(k[-6:]) for k in gt)
    other_gt = np.concatenate([b for k, b in gts_all.items() if not k.startswith(scene + "_frame_") and len(b)])
    size = (float(np.median(other_gt[:, 2] - other_gt[:, 0])), float(np.median(other_gt[:, 3] - other_gt[:, 1])))

    # DVS versions
    human = data[scene][0]
    uncertain = uncertain_boxes(scene)
    dvs_frames = [f + K for f in frames]
    if sources is not None:
        vs = {"human": ("human", 0.0, 0, {d: human.get(d, []) for d in dvs_frames})}
        for (model, seed), (path, cut) in sources.items():
            recs = records(np.load(path)["det"], cut)
            vs[f"{model} F2 s{seed}"] = (f"{model} F2", 0.0, seed, {d: recs.get(d, []) for d in dvs_frames})
        n_true = sum(len(v) for v in vs["human"][3].values())
        dvs = {n: dvs_scores(v[3], scene, dvs_frames, human, uncertain) for n, v in vs.items()}
        return predict_and_score(scene, vs, dvs, n_true, frames, gt, zone, coef, ratio, grid, size)
    f2_cut = json.load(open("results/zones/detector_zones/auto_corrections.json"))[scene]["confidence_cutoff"]
    det_recs = records(detections(scene)[0], min(c for c in DET_CUTS if c is not None))
    vs, n_true = variants(scene, frames, human, det_recs, f2_cut, SCENES.index(scene))
    dvs = {n: dvs_scores(v[3], scene, dvs_frames, human, uncertain) for n, v in vs.items()}
    # "matched": random errors with the detector's recall and precision at its F2 cut-off
    p_det, r_det, _ = dvs[next(n for n in vs if n.endswith("(F2)"))]
    true = vs["human"][3]
    for seed in SEEDS:
        rng = np.random.default_rng([SCENES.index(scene), 3, seed])
        kept = {d: [r for r in v if rng.random() < r_det] for d, v in true.items()}
        n_fake = int(round(sum(len(v) for v in kept.values()) * (1 / max(p_det, 1e-3) - 1)))
        sizes = np.array([r["box"][2:] for v in true.values() for r in v])
        for i, j in zip(rng.integers(len(dvs_frames), size=n_fake), rng.integers(len(sizes), size=n_fake)):
            w, h = sizes[j]
            x, y = rng.uniform(0, DVS_W - w), rng.uniform(0, DVS_H - h)
            kept[dvs_frames[i]].append(dict(box=(x, y, w, h), c=(x + w / 2, y + h / 2), key=False))
        vs[f"matched s{seed}"] = ("matched", 0.0, seed, kept)
        dvs[f"matched s{seed}"] = dvs_scores(kept, scene, dvs_frames, human, uncertain)
    return predict_and_score(scene, vs, dvs, n_true, frames, gt, zone, coef, ratio, grid, size)


def predict_and_score(scene, vs, dvs, n_true, frames, gt, zone, coef, ratio, grid, size):
    import cv2
    import numpy as np
    from thesis.data.dataset import DATA_DIR, RGB_W, RGB_H
    from thesis.zones.row_offset import K
    from thesis.data import scene6 as s6
    from thesis.common.scoring import evaluate
    from thesis.motion.motion_maps import read_frames, motion_maps, peaks
    from thesis.motion.reference_without_training import refine, dedupe, N_ZONE_PEAKS
    from thesis.fused_detector.score_zone_sources import IGNORE

    # detector without training on every version, motion only as the no-zone reference
    preds = {n: {} for n in vs}
    preds["motion only"] = {}
    masks6 = s6.load_masks("rgb") if scene == s6.SCENE else {}
    cap = cv2.VideoCapture(f"{DATA_DIR}/{scene}_rgb.mp4")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    everything = np.ones((RGB_H, RGB_W), bool)
    for i, f in enumerate(frames):
        stem = f"{scene}_frame_{f:06d}"
        m = motion_maps(read_frames(cap, f, n_video))["median"]
        for mk in masks6.values():
            if any(g in mk["frames"] for g in range(f - 10, f + 11)):
                m[max(0, mk["top"] - 10):mk["bottom"] + 10, max(0, mk["left"] - 10):mk["right"] + 10] = 0
        cache = {}
        for n, (_, _, _, recs) in vs.items():
            out = []
            for r in recs.get(f + K, []):
                if id(r) not in cache:
                    piece = zone.weights(grid, [r], coef, True).reshape(RGB_H, RGB_W) > 0.5
                    w, h = r["box"][2] * ratio, r["box"][3] * ratio
                    cache[id(r)] = [(*refine(m, x, y, max(w, h, 8)), w, h, m[y, x] / 255)
                                    for x, y in peaks(m, piece, N_ZONE_PEAKS) if m[y, x] > 0]
                out += cache[id(r)]
            preds[n][stem] = box_array(dedupe(out))
        preds["motion only"][stem] = box_array([(*refine(m, x, y, max(*size, 8)), *size, m[y, x] / 255)
                                                for x, y in peaks(m, everything, N_FRAME_PEAKS)])
        if i % 50 == 0:
            print(f"   {scene}: {i}/{len(frames)} frames", flush=True)
    cap.release()

    rows = []
    for n in preds:
        a = evaluate(preds[n], gt, IGNORE)[0]["all"]
        kind, level, seed = vs[n][:3] if n in vs else ("motion only", 0.0, 0)
        p, r, f1 = dvs.get(n, (float("nan"),) * 3)
        rows.append(dict(scene=scene, name=n, kind=kind, level=level, seed=seed, dvs_p=p, dvs_r=r, dvs_f1=f1,
                         ap_circle=a["ap_circle"], ap_iou=a["ap_iou"]))
    print(f"   {scene}: done ({len(frames)} frames, {n_true} human DVS boxes)", flush=True)
    return rows


def box_array(items):
    """(cx, cy, w, h, conf) tuples -> (n, 5) x1, y1, x2, y2, conf."""
    import numpy as np
    a = np.array(items, float).reshape(-1, 5)
    return np.c_[a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2, a[:, 4]]


def summary(rows):
    import numpy as np
    from thesis.zones.final_zones import SCENES
    groups = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["level"])].append(r)
    order = ["human", "miss", "false", "matched", "detector F2", "detector",
             "YOLOv7 F2", "YOLOv8l F2", "YOLO11l F2", "motion only"]
    print(f"\n{'version':16s} {'DVS P':>6s} {'DVS R':>6s} {'DVS F1':>6s} | {'AP circle':>9s} {'AP IoU':>7s} | "
          + " ".join(f"{s[:7]:>7s}" for s in SCENES) + "   (AP circle per scene)")
    for kind, level in sorted(groups, key=lambda k: (order.index(k[0]), k[1] if k[0] != "false" else -k[1])):
        g = groups[(kind, level)]
        mean = lambda key: np.nanmean([r[key] for r in g])
        per = [np.mean([r["ap_circle"] for r in g if r["scene"] == s]) for s in SCENES]
        label = kind if kind in ("human", "matched", "motion only") or kind.endswith("F2") else f"{kind} {level:.2f}"
        seeds = sorted({r["seed"] for r in g})
        if len(seeds) > 1 and kind.endswith("F2"):  # spread of the mean AP over the seeds
            sd = np.std([np.mean([r["ap_circle"] for r in g if r["seed"] == k]) for k in seeds], ddof=1)
            label = f"{kind} ({len(seeds)}s, sd {sd:.3f})"
        print(f"{label:16s} {mean('dvs_p'):6.2f} {mean('dvs_r'):6.2f} {mean('dvs_f1'):6.2f} | "
              f"{mean('ap_circle'):9.3f} {mean('ap_iou'):7.3f} | " + " ".join(f"{v:7.2f}" for v in per))
    print("\nmeans over the six scenes (and the 3 seeds of random versions); DVS P/R/F1 on the DVS frames f-1 of the "
          "labelled RGB frames, every box counted.")


def detector_sources():
    """scene -> {(model, seed): (npz path, F2 cut-off chosen on the other five scenes)}, complete seeds only."""
    import numpy as np
    from thesis.zones.final_zones import SCENES
    from thesis.experiments.dvs_detector.yolo_versions import MODELS, scores
    out = {s: {} for s in SCENES}
    for model, seeds in MODELS.items():
        for k, p in seeds.items():
            if not all(os.path.exists(p.format(s=s)) and len(np.load(p.format(s=s))["det"]) for s in SCENES):
                print(f"{model} seed {k}: incomplete or a run without boxes -- left out", flush=True)
                continue
            for s, (_, _, _, cut) in scores(p).items():
                out[s][(model, k)] = (p.format(s=s), cut)
            print(f"{model} seed {k}: cut-offs " + " ".join(f"{out[s][(model, k)][1]:.3f}" for s in SCENES),
                  flush=True)
    return out


def main():
    if sys.argv[1:] == ["summary"]:
        return summary(json.load(open(f"{OUT_DIR}/results.json")))
    if sys.argv[1:] == ["detectors", "summary"]:
        return summary(json.load(open(f"{OUT_DIR}/results_detectors.json")))
    from thesis.zones.final_zones import SCENES
    os.makedirs(OUT_DIR, exist_ok=True)
    if sys.argv[1:] == ["detectors"]:
        sources = detector_sources()
        with Pool(len(SCENES)) as pool:
            rows = [r for part in pool.starmap(run_scene, [(s, sources[s]) for s in SCENES]) for r in part]
        with open(f"{OUT_DIR}/results_detectors.json", "w") as f:
            json.dump(rows, f, indent=1)
        summary(rows)
        return print(f"\nwrote {OUT_DIR}/results_detectors.json")
    with Pool(len(SCENES)) as pool:
        rows = [r for part in pool.map(run_scene, SCENES) for r in part]
    with open(f"{OUT_DIR}/results.json", "w") as f:
        json.dump(rows, f, indent=1)
    summary(rows)
    print(f"\nwrote {OUT_DIR}/results.json")


GREY, BLUE, ORANGE, GREEN, INK, INK2, GRID, SURFACE = ("#8a8984", "#2a78d6", "#eb6834", "#2f9e6e", "#0b0b0b",
                                                      "#52514e", "#e4e3df", "#fcfcfb")


def plot():
    """One panel: how wrong the DVS input is (x) against the AP in the RGB video (y), one line per kind of error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import numpy as np

    rows = json.load(open(f"{OUT_DIR}/results.json"))

    def curve(kind, error):
        """(share of errors, AP circle), mean over scenes and seeds, sorted; the human annotation at 0 errors."""
        pts = []
        for k in ("human", kind):
            for lv in sorted({r["level"] for r in rows if r["kind"] == k}):
                g = [r for r in rows if r["kind"] == k and r["level"] == lv]
                pts.append((np.mean([error(r) for r in g]), np.mean([r["ap_circle"] for r in g])))
        return sorted(pts)

    no_zone = np.mean([r["ap_circle"] for r in rows if r["kind"] == "motion only"])
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for kind, error, colour, label, dy in (
            ("false", lambda r: 1 - r["dvs_p"], ORANGE, "false DVS boxes added", 24),
            ("miss", lambda r: 1 - r["dvs_r"], BLUE, "insects missed by the DVS", -18)):
        pts = curve(kind, error)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=colour, lw=2.5, ms=6, zorder=3)
        ax.annotate(label, pts[-1], xytext=(0, dy), textcoords="offset points", ha="right", color=colour,
                    fontsize=13)
    ax.plot(0, curve("miss", lambda r: 1 - r["dvs_r"])[0][1], "*", color=INK, ms=16, zorder=4)
    ax.annotate("human DVS boxes\n(no errors)", (0, 0.845), xytext=(10, 10), textcoords="offset points",
                color=INK2, fontsize=11)
    ax.axhline(no_zone, color=GREY, lw=1.5, ls="--", zorder=2)
    ax.text(0.81, no_zone + 0.015, "without zones", color=GREY, fontsize=11, ha="right")
    ax.set_xlabel("share of errors in the DVS input", color=INK2)
    ax.set_ylabel("AP in the RGB video", color=INK2)
    ax.set_xlim(-0.03, 0.82)
    ax.set_ylim(0, 0.95)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{OUT_DIR}/degradation.{ext}", dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT_DIR}/degradation.png/.pdf/.svg")


if __name__ == "__main__":
    plot() if sys.argv[1:] == ["plot"] else main()
