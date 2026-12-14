#!/bin/bash
# DVS detector: YOLOv7 on DVS frames, leave-one-scene-out, then detection on every video frame.
# 6 jobs, index = left-out scene:
#   sbatch train_dvs_yolov7.slurm
# Recipe: yolov7.pt, 50 epochs, 1280 px, batch 8, hyp.scratch.p5. Dataset: dvs_detector/build_dataset.py.
# Output: runs/train/dvs_<scene>/, runs/detect/dvs_<scene>/labels (<scene>_dvs_<n>.txt, n = video frame + 1)
#
#SBATCH --job-name=dvs
#SBATCH --array=0-5
#SBATCH --partition=gpuh200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.out
#SBATCH --error=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.err

set -euo pipefail

SCENES=(1_l-l-l 2_l-h-l 3_m-h-h 4_m-m-h 5_h-l-h 6_h-h-h)
SCENE="${SCENES[$SLURM_ARRAY_TASK_ID]}"
RUN="dvs_${SCENE}"
DATA_DIR=${PALMA_ROOT:-/scratch/tmp/$USER}/data/insect_dataset_dvs
DATA="$DATA_DIR/folds/${SCENE}.yaml"
VIDEO=f"{PALMA_DATA}/dvs_videos/${SCENE}_dvs.mp4"

echo "left-out scene : $SCENE"
echo "run name       : $RUN"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

# Preflight
[ -f test_zone.py ] || { echo "test_zone.py missing in $(pwd)" >&2; exit 1; }
[ -f "$DATA" ] || { echo "$DATA missing -- rsync dataset_dvs first" >&2; exit 1; }
[ -f "$VIDEO" ] || { echo "$VIDEO missing -- copy the DVS videos first" >&2; exit 1; }
for d in "runs/train/$RUN" "runs/test/$RUN" "runs/detect/$RUN"; do
  [ ! -e "$d" ] || { echo "$d exists -- remove it first" >&2; exit 1; }
done
echo "train images: $(wc -l < "$DATA_DIR/folds/${SCENE}_train.txt"), val images: $(wc -l < "$DATA_DIR/folds/${SCENE}_val.txt")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun python3 train.py \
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

# predictions on the labelled frames of the left-out scene (one RESULT line)
srun python3 test_zone.py \
  --weights "runs/train/$RUN/weights/last.pt" \
  --data "$DATA" \
  --zone-mode off \
  --img-size 1280 --batch-size 8 --device 0 \
  --name "$RUN"

# predictions on every frame of the left-out scene's video (per-frame output to a file, not the log)
srun python3 detect.py \
  --weights "runs/train/$RUN/weights/last.pt" \
  --source "$VIDEO" \
  --img-size 1280 --conf-thres 0.01 --iou-thres 0.45 \
  --save-txt --save-conf --nosave --no-trace --device 0 \
  --name "$RUN" --project runs/detect > "logs/detect_${RUN}.txt" 2>&1
echo "DETECT $RUN video frames $(ffprobe -v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 "$VIDEO" 2>/dev/null || echo '?') frames with detections $(ls "runs/detect/$RUN/labels" | wc -l)"
