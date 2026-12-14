"""
DVS detector with YOLOv8 / YOLO11 (Ultralytics), runs on PALMA. Recipe as train_dvs_yolov7.slurm;
then detection on every frame of the left-out scene's DVS video.

    python3 train_dvs_ultralytics.py --model yolov8l.pt --scene 1_l-l-l --seed 0
Restartable (resumes from last.pt). AMP=0: train in fp32 (for YOLO11l runs whose BatchNorm became NaN).
SMOKE=1: 1 epoch on 5 % of the images, outputs end in _smoke.
Output: npz with det (n, 6) = video frame, x1, y1, x2, y2, conf (DVS px) and n_video.
"""

import argparse
import os
import shutil

import torch

import numpy as np
import ultralytics.data.dataset
from ultralytics import YOLO

# All folds share labels/all, so Ultralytics would write one labels/all.cache for all
# jobs; jobs starting together then rename it away under each other (FileNotFoundError,
# job 47643409). The cache is only a speed-up (seconds here), so it is not written --
# but the original also stamps the version into the labels, which get_labels() pops.


def no_cache_file(prefix, path, x, version):
    x["version"] = version


ultralytics.data.dataset.save_dataset_cache_file = no_cache_file

ROOT = os.environ.get("PALMA_ROOT", f"/scratch/tmp/{os.environ.get('USER', 'user')}")
DATA_DIR = f"{ROOT}/data/insect_dataset_dvs"
VIDEO_DIR = f"{ROOT}/data/dvs_videos"
RUNS = f"{ROOT}/ultra/runs"
SMOKE = os.environ.get("SMOKE") == "1"
AMP = os.environ.get("AMP", "1") == "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)  # yolov8l.pt / yolo11l.pt (in weights/)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    name = f"dvs_{a.model.split('.')[0]}_{a.scene}_s{a.seed}" + ("_smoke" if SMOKE else "")
    out = f"{RUNS}/frames/{name}.npz"
    run_dir = f"{RUNS}/train/{name}"
    last = f"{run_dir}/weights/last.pt"
    if os.path.exists(out):
        print(f"RESULT {name} already done -> {out}", flush=True)
        return
    if os.path.isdir(run_dir) and not os.path.exists(last):
        print(f"CHECK {run_dir} has no last.pt (killed in the first epoch) -- starting again", flush=True)
        shutil.rmtree(run_dir)

    if os.path.exists(last):
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        if ckpt.get("optimizer") is not None:  # stripped after the final epoch
            print(f"CHECK resuming {name} after epoch {ckpt['epoch'] + 1}", flush=True)
            YOLO(last).train(resume=True)
        else:
            print(f"CHECK training of {name} already finished", flush=True)
    else:
        train(a, name)
    print(f"CHECK trained {last}", flush=True)
    detect(a, name, last, out)


def train(a, name):
    YOLO(f"weights/{a.model}").train(data=f"{DATA_DIR}/folds/{a.scene}.yaml", imgsz=1280, epochs=1 if SMOKE else 50, batch=8,
                fraction=0.05 if SMOKE else 1.0, amp=AMP, workers=4, device=0,
                seed=a.seed, deterministic=True, val=False, plots=False, project=f"{RUNS}/train", name=name,
                exist_ok=False)


def detect(a, name, last, out):
    model = YOLO(last)
    rows, n_video = [], 0
    for fr, r in enumerate(model.predict(f"{VIDEO_DIR}/{a.scene}_dvs.mp4", stream=True, imgsz=1280, conf=0.01,
                                         iou=0.45, max_det=300, device=0, verbose=False)):
        b = r.boxes
        if len(b):
            rows.append(np.c_[np.full(len(b), fr), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()])
        n_video = fr + 1
        if SMOKE and n_video == 100:
            break
    det = np.concatenate(rows) if rows else np.zeros((0, 6))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", det=det, n_video=n_video)
    os.replace(out + ".tmp.npz", out)
    print(f"CHECK amp {AMP}", flush=True)
    print(f"RESULT {name} video frames {n_video} frames with detections {len(np.unique(det[:, 0]))} "
          f"boxes {len(det)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
