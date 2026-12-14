"""
Channel test: copies of the setup-1 images with one channel set to zero (nozone, nomotion, nogrey).

Output: added to work/dataset_m3/ (images and folds)
Run: python -m thesis.experiments.input_channels.build_datasets
"""

import os

import cv2
import numpy as np

from thesis.zones.final_zones import SCENES
from thesis.fused_detector.build_dataset import OUT, PALMA_DIR

PREVIEW_DIR = "results/experiments/input_channels/build_datasets"
VARIANTS = {"nozone": 0, "nomotion": 1, "nogrey": 2}  # channel set to zero (stored order: blue, green, red)
TEXT = {"nozone": "grey frame (red) + motion (green), zone removed",
        "nomotion": "grey frame (red) + zone (blue), motion removed",
        "nogrey": "motion (green) + zone (blue), grey frame removed"}


def main():
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    stems = sorted(f[:-4] for f in os.listdir(f"{OUT}/A/images/all"))
    for v in VARIANTS:
        os.makedirs(f"{OUT}/{v}/images/all", exist_ok=True)
        if not os.path.islink(f"{OUT}/{v}/labels"):
            os.symlink("../A/labels", f"{OUT}/{v}/labels")
    shown = {s: next(st for st in stems if st.startswith(s)) for s in ("3_m-h-h",)}
    for i, stem in enumerate(stems):
        img = cv2.imread(f"{OUT}/A/images/all/{stem}.png")
        for v, ch in VARIANTS.items():
            out = img.copy()
            out[..., ch] = 0
            cv2.imwrite(f"{OUT}/{v}/images/all/{stem}.png", out)
            if stem in shown.values():
                small = cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                cap = np.zeros((32, small.shape[1], 3), np.uint8)
                cv2.putText(cap, f"{stem}, variant '{v}': {TEXT[v]}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(f"{PREVIEW_DIR}/{stem}_{v}.jpg", np.vstack([small, cap]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if i % 200 == 0:
            print(f"{i}/{len(stems)} images", flush=True)

    by_scene = {s: [st for st in stems if st.startswith(s + "_frame_")] for s in SCENES}
    for scene in SCENES:
        train = [st for other in SCENES if other != scene for st in by_scene[other]]
        for v in VARIANTS:
            for name, items in (("train", train), ("test", by_scene[scene])):
                with open(f"{OUT}/folds/{scene}_{v}_{name}.txt", "w") as f:
                    f.writelines(f"{PALMA_DIR}/{v}/images/all/{st}.png\n" for st in items)
            with open(f"{OUT}/folds/{scene}_{v}.yaml", "w") as f:
                f.write(f"# the fused input channel test: {TEXT[v]}; training boxes A; left-out scene {scene}\n"
                        f"train: {PALMA_DIR}/folds/{scene}_{v}_train.txt\n"
                        f"val: {PALMA_DIR}/folds/{scene}_{v}_test.txt\n\nnc: 1\nnames: ['insect']\n")
    for v in VARIANTS:
        d = f"{OUT}/{v}/images/all"
        size = sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d)) / 1e9
        print(f"{v:9s} {len(os.listdir(d))} images, {size:.1f} GB, labels -> {os.readlink(f'{OUT}/{v}/labels')} "
              f"({len(os.listdir(f'{OUT}/{v}/labels/all'))} files)")
    print(f"folds: {len([f for f in os.listdir(f'{OUT}/folds') if f.endswith('.yaml')])} yaml files;  "
          f"previews of one frame per variant: {PREVIEW_DIR}/")


if __name__ == "__main__":
    main()
