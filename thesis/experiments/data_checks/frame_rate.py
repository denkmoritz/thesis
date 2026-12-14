"""
Real frame rate of each scene: fps stored in the .mp4 files vs trigger timestamps in the .h5 file.

Run: python -m thesis.experiments.data_checks.frame_rate
"""

import cv2
import h5py
from thesis.config import DATASET

VIDEO_DIR = f"{DATASET}"
H5_DIR = f"{DATASET}"
SCENES = ["1_l-l-l", "2_l-h-l", "3_m-h-h", "4_m-m-h", "5_h-l-h", "6_h-h-h"]

print(f"{'scene':8s} | {'RGB mp4 (OpenCV)':>18s} | {'DVS mp4 (OpenCV)':>18s} | {'triggers in .h5':>32s} | {'events':>8s}")
print(f"{'':8s} | {'fps':>6s} {'frames':>7s} {'sec':>4s}| {'fps':>6s} {'frames':>7s} {'sec':>4s}| "
      f"{'triggers':>8s} {'real sec':>8s} {'real fps':>8s} {'ms/frame':>8s}| {'real sec':>8s}")
for scene in SCENES:
    cols = []
    for cam in ("rgb", "dvs"):
        cap = cv2.VideoCapture(f"{VIDEO_DIR}/{scene}_{cam}.mp4")
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        cols.append(f"{fps:6.1f} {n:7d} {n / fps:4.0f}")

    name = scene if scene != "6_h-h-h" else "6_h-h-h_filtered"
    with h5py.File(f"{H5_DIR}/{name}.h5", "r") as h:
        t = h["EXTERNAL_TRIGGERS/corrected_positive"]["t"]  # exposure starts, microseconds
        ev = h["CD/events"]
        event_sec = (int(ev[-1]["t"]) - int(ev[0]["t"])) / 1e6
    real_sec = (int(t[-1]) - int(t[0])) / 1e6
    n_frames = len(t) - 1
    print(f"{scene:8s} | {cols[0]} | {cols[1]} | {len(t):8d} {real_sec:8.1f} {n_frames / real_sec:8.1f} "
          f"{1000 * real_sec / n_frames:8.2f} | {event_sec:8.1f}")
