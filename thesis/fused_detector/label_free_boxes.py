"""
Write the label-free training boxes B2: as B of fused_detector/build_dataset.py, but the box is
the motion blob at 25 % of the peak (rule from experiments/training_boxes/box_size.py).

Output: work/dataset_m3/B2/ and folds/{scene}_B2_*
Run: python -m thesis.fused_detector.label_free_boxes
"""

import os

import numpy as np

from thesis.data.dataset import RGB_W, RGB_H
from thesis.zones.final_zones import SCENES
from thesis.fused_detector.build_dataset import OUT, PALMA_DIR, write_labels
from thesis.experiments.training_boxes.box_size import CACHE, RULES, box

RULE = next(r for r in RULES if r[0] == "blob 0.25")


def main():
    c = np.load(CACHE)
    boxes = {}
    for row, crop in zip(c["rows"], c["crops"]):
        stem = f"{SCENES[int(row[0])]}_frame_{int(row[1]):06d}"
        b = box(RULE, row, crop)
        kept = boxes.setdefault(stem, [])
        if all(np.hypot(b[0] - q[0], b[1] - q[1]) > 12 for q in kept):
            kept.append(b)
    os.makedirs(f"{OUT}/B2/labels/all", exist_ok=True)
    if not os.path.islink(f"{OUT}/B2/images"):
        os.symlink("../A/images", f"{OUT}/B2/images")
    stems = sorted(f[:-4] for f in os.listdir(f"{OUT}/A/images/all"))
    for stem in stems:
        clipped = [(min(max(x, 0), RGB_W - 1), min(max(y, 0), RGB_H - 1), w, h) for x, y, w, h in boxes.get(stem, [])]
        write_labels(f"{OUT}/B2/labels/all/{stem}.txt", clipped)
    for scene in SCENES:
        train = [s for s in stems if not s.startswith(scene + "_frame_")]
        test = [s for s in stems if s.startswith(scene + "_frame_")]
        with open(f"{OUT}/folds/{scene}_B2_train.txt", "w") as f:
            f.writelines(f"{PALMA_DIR}/B2/images/all/{s}.png\n" for s in train)
        with open(f"{OUT}/folds/{scene}_B2_test.txt", "w") as f:  # test always with the human labels (A)
            f.writelines(f"{PALMA_DIR}/A/images/all/{s}.png\n" for s in test)
        with open(f"{OUT}/folds/{scene}_B2.yaml", "w") as f:
            f.write(f"# the fused input, training boxes B2 (label-free, blob at 25 % of the peak), left-out scene {scene}\n"
                    f"train: {PALMA_DIR}/folds/{scene}_B2_train.txt\nval: {PALMA_DIR}/folds/{scene}_B2_test.txt\n\n"
                    f"nc: 1\nnames: ['insect']\n")
        n = sum(len(boxes.get(s, [])) for s in test)
        print(f"{scene}: {len(test)} images, {n} B2 boxes")
    print(f"wrote {OUT}/B2 ({len(stems)} label files) and 6 fold yaml files")


if __name__ == "__main__":
    main()
