#!/bin/bash
# train_dvs_yolov7.slurm with seed offsets 1 and 2 (train_seed.py).
# 12 jobs, index -> scene = index / 2, seed offset = index % 2 + 1; restartable:
#   sbatch --partition=requeue-gpu --gres=gpu:a40:1 --time=12:00:00 train_dvs_yolov7_seeds.slurm
# Output: runs/train/dvs_<scene>_s<k>/, runs/frames/dvs_yolov7_<scene>_s<k>.npz
#
#SBATCH --job-name=dvss
#SBATCH --array=0-11
#SBATCH --partition=gpuh200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.out
#SBATCH --error=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

SCENES=(1_l-l-l 2_l-h-l 3_m-h-h 4_m-m-h 5_h-l-h 6_h-h-h)
SCENE="${SCENES[$((SLURM_ARRAY_TASK_ID / 2))]}"
export SEED_OFFSET=$((SLURM_ARRAY_TASK_ID % 2 + 1))
RUN="dvs_${SCENE}_s${SEED_OFFSET}"
DATA_DIR=${PALMA_ROOT:-/scratch/tmp/$USER}/data/insect_dataset_dvs
DATA="$DATA_DIR/folds/${SCENE}.yaml"
VIDEO=f"{PALMA_DATA}/dvs_videos/${SCENE}_dvs.mp4"
TRAIN_DIR="runs/train/$RUN"
LAST="$TRAIN_DIR/weights/last.pt"
OUT="runs/frames/dvs_yolov7_${SCENE}_s${SEED_OFFSET}.npz"

echo "run $RUN  seed offset $SEED_OFFSET  (start $(date), restart count ${SLURM_RESTART_COUNT:-0})"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

if [ -f "$OUT" ]; then echo "RESULT $RUN already done -> $OUT"; exit 0; fi
[ -f train_seed.py ] || { echo "train_seed.py missing in $(pwd)" >&2; exit 1; }
[ -f "$DATA" ] || { echo "$DATA missing" >&2; exit 1; }
[ -f "$VIDEO" ] || { echo "$VIDEO missing" >&2; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f "$TRAIN_DIR/TRAINING_DONE" ]; then
  echo "CHECK training of $RUN already finished"
elif [ -f "$LAST" ]; then
  echo "CHECK resuming $RUN from $LAST"
  srun python3 train_seed.py --resume "$LAST"
  touch "$TRAIN_DIR/TRAINING_DONE"
else
  [ ! -e "$TRAIN_DIR" ] || { echo "CHECK $TRAIN_DIR has no last.pt (killed in the first epoch) -- starting again"; rm -rf "$TRAIN_DIR"; }
  srun python3 train_seed.py \
    --weights weights/yolov7.pt \
    --cfg cfg/training/yolov7.yaml \
    --data "$DATA" \
    --hyp data/hyp.scratch.p5.yaml \
    --img-size 1280 1280 \
    --batch-size 8 \
    --epochs 50 \
    --workers 4 \
    --device 0 \
    --name "$RUN" \
    --project ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7/runs/train
  touch "$TRAIN_DIR/TRAINING_DONE"
fi
echo "CHECK trained $LAST"

# predictions on every frame of the left-out scene's video, then packed into one npz
rm -rf "runs/detect/$RUN"
srun python3 detect.py \
  --weights "$LAST" \
  --source "$VIDEO" \
  --img-size 1280 --conf-thres 0.01 --iou-thres 0.45 \
  --save-txt --save-conf --nosave --no-trace --device 0 \
  --name "$RUN" --project runs/detect > "logs/detect_${RUN}.txt" 2>&1

mkdir -p runs/frames
python3 - "runs/detect/$RUN/labels" "$SCENE" "$VIDEO" "$OUT" <<'EOF'
# YOLOv7 names the files <scene>_dvs_<n>.txt with n = video frame + 1 (dvs_detector/score.py)
import glob, os, sys
import cv2
import numpy as np
labels, scene, video, out = sys.argv[1:]
W, H = 1280, 720
rows = []
for p in glob.glob(f"{labels}/{scene}_dvs_*.txt"):
    a = np.loadtxt(p, ndmin=2)
    fr = int(p.rsplit("_", 1)[1][:-4]) - 1
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    rows.append(np.c_[np.full(len(a), fr), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, a[:, 5]])
det = np.concatenate(rows) if rows else np.zeros((0, 6))
n_video = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
np.savez_compressed(out + ".tmp.npz", det=det, n_video=n_video)
os.replace(out + ".tmp.npz", out)
print(f"RESULT {os.path.basename(out)[:-4]} video frames {n_video} frames with detections "
      f"{len(np.unique(det[:, 0]))} boxes {len(det)} -> {out}")
EOF
