"""
Data for the three-seed tracking figures (notebooks/results_tracking.ipynb); nothing is re-scored.

Output: results/figure_data/tracking_seeds_data.npz
Run: python -m thesis.figures.tracking_seeds_data
"""

import json
import os

import numpy as np

from thesis.common import seeds as sd
from thesis.tracking import rgb_tracking as c
from thesis.zones.final_zones import SCENES

DATA = "results/figure_data/tracking_seeds_data.npz"


def main():
    labels = {s: c.rgb_reference(s)[2] for s in SCENES}
    out = {}
    for k in sd.SEEDS:
        st = json.load(open(f"{sd.out('results/tracking/rgb_tracking', k)}/settings.json"))["fused"]
        for s in SCENES:
            conf, hit, _ = c.curve(np.load(sd.rgb_all(s, "fused", k))["det"], labels[s])
            cut = st[s]["start_cut"]
            out[f"s{k}|{s}|conf"], out[f"s{k}|{s}|hit"] = conf, hit
            out[f"s{k}|{s}|start_cut"] = np.array(cut)
            print(f"seed {k} {s}: start cut-off {cut:.3f}, fused boxes on a label above it "
                  f"{100 * np.mean(conf[hit] >= cut):5.1f} % (median confidence {np.median(conf[hit]):.2f})")
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **out)
    print("wrote", DATA)


if __name__ == "__main__":
    main()
