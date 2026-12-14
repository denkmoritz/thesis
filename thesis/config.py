"""Where the inputs live. Every path can be overridden with an environment variable.

All scripts are run from the repository root (python -m thesis.<...>); relative paths
below are relative to it. Results are written to results/.
"""
import os

# Dataset of Gebauer et al. (2024): <scene>_rgb.mp4, <scene>_dvs.mp4, <scene>_annotation.csv,
# <scene>.h5 and the privacy masks of scene 6 (6_h-h-h_{dvs,rgb}_masks.json).
# Scene 6 is published as *_filtered*; see README for the three links it needs.
DATASET = os.environ.get("THESIS_DATASET", "data/dataset")

# Stereo calibration recording (dvs.mp4, rgb.mp4) and the per-day board recordings (appendix).
CALIBRATION_VIDEOS = os.environ.get("THESIS_CALIBRATION_VIDEOS", "data/ictrap-2022-calibration")
DAY_CALIBRATION = os.environ.get("THESIS_DAY_CALIBRATION", "data/calibration_days")

# My labels (shipped in labels/): RGB labels of all six scenes (YOLO format, labels/<scene>_frame_NNNNNN.txt;
# images/ rebuilt from the videos by thesis/data/extract_label_frames.py), dense clips (CVAT XML).
RGB_LABELS = os.environ.get("THESIS_RGB_LABELS", "labels/rgb")
DENSE_LABELS = os.environ.get("THESIS_DENSE_LABELS", "labels/dense")

# YOLO training sets written by the build_dataset scripts (several GB each).
WORK = os.environ.get("THESIS_WORK", "work")

# The same training sets on PALMA (copied there with rsync before training).
PALMA_DATA = os.environ.get("PALMA_DATA", f"/scratch/tmp/{os.environ.get('USER', 'user')}/data")

# Stereo calibration written by thesis/calibration/stereo_calibration.py.
CALIBRATION = "results/calibration/stereo_calibration.npz"
