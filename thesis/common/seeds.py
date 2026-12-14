"""
Seed of the tracking chain: --seed k or TRACK_SEED (default 0).

Seed k uses the DVS and RGB networks of seed k; the zone geometry stays from DVS seed 0.
Seed 0 writes to the usual paths, seed k to results/seeds/s<k>/<same sub-path>.
"""

import os
import sys

SEEDS = (0, 1, 2)


def _read():
    if "--seed" in sys.argv:
        return int(sys.argv[sys.argv.index("--seed") + 1])
    return int(os.environ.get("TRACK_SEED", "0"))


SEED = _read()
assert SEED in SEEDS, f"seed must be one of {SEEDS}, not {SEED}"
SUFFIX = f"_s{SEED}" if SEED else ""  # file suffix of the seed-k networks
ROOT = "results/"


def out(path, seed=None):
    """Output path of the given seed (default: the current one): unchanged for seed 0."""
    seed = SEED if seed is None else seed
    assert path.startswith(ROOT), path
    return path if seed == 0 else f"{ROOT}seeds/s{seed}/{path[len(ROOT):]}"


def dvs_detections(seed=None):
    """Path pattern ({s} = scene) of the YOLOv7 DVS detections on every frame."""
    seed = SEED if seed is None else seed
    return "results/runs/dvs/frames/{s}.npz" if seed == 0 else \
        f"results/runs/dvs_ultra/frames/dvs_yolov7_{{s}}_s{seed}.npz"


def rgb_all(scene, model, seed=None):
    """RGB detections on every frame (tracking/rgb_all_frames_prepare.py / _check.py) of one model (fused | nozone)."""
    seed = SEED if seed is None else seed
    return f"results/tracking/rgb_all_frames/rgb_all/{scene}_{model}" + (f"_s{seed}" if seed else "") + ".npz"
