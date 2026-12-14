"""
Check the PALMA all-frames detections against the earlier predictions on the labelled frames
(same boxes, confidence difference, AP), and count frames at YOLOv7's 300-box cap.

Run: python -m thesis.tracking.rgb_all_frames_check [--seed 1|2]
"""

import numpy as np

from thesis.common import seeds as sd
from thesis.common.scoring import evaluate, load_dir, score_matrix
from thesis.zones.final_zones import SCENES
from thesis.config import WORK

ALL = "results/tracking/rgb_all_frames/rgb_all"
OLD = {"fused": "results/runs/m3d/m3d_{scene}_A{suffix}/labels",
       "nozone": "results/runs/m3/m3_{scene}_nozone{suffix}/labels"}
GT = f"{WORK}/dataset_m3d/A/labels/all"
KEEP = 0.01
MAX_DET = 300


def main():
    gts = load_dir(GT)
    print(f"seed {sd.SEED}: all-frames files {sd.rgb_all('<scene>', '<model>')}, earlier runs "
          f"{OLD['fused'].format(scene='<scene>', suffix=sd.SUFFIX)} and the no-zone one")
    print(f"{'scene':8s} {'model':6s} | {'same boxes':>10s} {'conf diff':>9s} | {'AP earlier':>10s} {'AP new':>7s} | "
          f"{'boxes / frame':>13s} {'frames at cap':>13s}")
    for scene in SCENES:
        gt = {s: b for s, b in gts.items() if s.startswith(scene + "_frame_")}
        for name in ("fused", "nozone"):
            d = np.load(sd.rgb_all(scene, name))
            det, n_video = d["det"], int(d["n_video"])
            per = np.bincount(det[:, 0].astype(int), minlength=n_video)
            old = {s: b[b[:, 4] >= KEEP] for s, b in load_dir(OLD[name].format(scene=scene, suffix=sd.SUFFIX)).items() if s in gt}
            new = {}
            for s in gt:
                r = det[det[:, 0] == int(s[-6:])]
                new[s] = r[:, 1:6]
            same, n_old, dconf = 0, 0, []
            for s in gt:
                a, b = old.get(s, np.zeros((0, 5))), new[s]
                n_old += len(a)
                if len(a) and len(b):
                    iou = score_matrix(a, b, "iou")
                    j = iou.argmax(1)
                    ok = iou[np.arange(len(a)), j] >= 0.9
                    same += ok.sum()
                    dconf += list(np.abs(a[ok, 4] - b[j[ok], 4]))
            ap_old = evaluate({s: old.get(s, np.zeros((0, 5))) for s in gt}, gt)[0]["all"]["ap_circle"]
            ap_new = evaluate(new, gt)[0]["all"]["ap_circle"]
            print(f"{scene:8s} {name:6s} | {100 * same / max(n_old, 1):9.1f}% {np.median(dconf) if dconf else 0:9.4f} | "
                  f"{ap_old:10.3f} {ap_new:7.3f} | {per.mean():13.1f} {100 * np.mean(per >= MAX_DET):12.1f}%")
    print("\nsame boxes = of 100 earlier boxes (conf >= 0.01) on the labelled frames, how many the all-frames run also "
          "has (IoU >= 0.9); conf diff = typical change of their confidence.")
    print("AP = average precision with the circle rule against my RGB labels on the labelled frames (1 = perfect); "
          "earlier and new should be the same.")
    print(f"frames at cap = frames where the model returned {MAX_DET} boxes, YOLOv7's limit per image (the weakest "
          "boxes are then cut).")


if __name__ == "__main__":
    main()
