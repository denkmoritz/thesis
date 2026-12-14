"""
Share of label-free training boxes (B2) that lie on a human RGB label (circle rule), and frames without a B2 box.

Run: python -m thesis.experiments.training_boxes.boxes_on_insects
"""

import numpy as np

from thesis.common.scoring import load_dir, score_matrix
from thesis.zones.final_zones import SCENES
from thesis.fused_detector.build_dataset import OUT


def main():
    human = load_dir(f"{OUT}/A/labels/all")
    b2 = load_dir(f"{OUT}/B2/labels/all")
    stems = sorted(human)  # B2 has a label file (maybe empty) for every image of A
    print("B2 boxes (zones from the human DVS annotation) on a human RGB label, circle rule\n")
    head = f"{'scene':8s} | {'frames':>6s} {'no B2':>6s} | {'B2 boxes':>8s} {'on label':>8s} {'share':>7s}"
    print(head)
    print("-" * len(head))
    total = np.zeros(4, int)
    for i, scene in enumerate(SCENES, start=1):
        frames = [s for s in stems if s.startswith(f"{i}_")]
        boxes = hits = empty = 0
        for s in frames:
            pred, gt = b2.get(s, np.zeros((0, 5))), human[s]
            empty += len(pred) == 0
            if len(pred) and len(gt):
                hits += int((score_matrix(pred, gt, "circle") > 0).any(axis=1).sum())
            boxes += len(pred)
        row = np.array([len(frames), empty, boxes, hits])
        total += row
        print(f"{scene:8s} | {row[0]:6d} {row[1]:6d} | {row[2]:8d} {row[3]:8d} {100 * row[3] / row[2]:6.1f}%")
    print("-" * len(head))
    print(f"{'all':8s} | {total[0]:6d} {total[1]:6d} | {total[2]:8d} {total[3]:8d} "
          f"{100 * total[3] / total[2]:6.1f}%")


if __name__ == "__main__":
    main()
