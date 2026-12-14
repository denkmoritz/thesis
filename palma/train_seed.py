"""
Run YOLOv7's train.py with its fixed seed shifted by SEED_OFFSET (runs on PALMA; train.py unchanged).

    SEED_OFFSET=1 python3 train_seed.py --weights ... (same arguments as train.py)
"""

import os
import runpy
import sys

import utils.general as general

OFFSET = int(os.environ["SEED_OFFSET"])
_original = general.init_seeds


def init_seeds(seed=0):
    print(f"train_seed.py: seed {seed} -> {seed + OFFSET}")
    _original(seed + OFFSET)


general.init_seeds = init_seeds
sys.argv = ["train.py"] + sys.argv[1:]
runpy.run_path("train.py", run_name="__main__")
