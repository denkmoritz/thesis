#!/bin/bash
# RGB detections on every video frame (tracking/rgb_all_frames.py), seed-0 models fused and nozone.
# 6 jobs = 6 scenes:
#   sbatch detect_rgb_all_frames.slurm
#   sbatch --array=2 detect_rgb_all_frames.slurm                  # only scene 3
#   sbatch --export=ALL,ONLY=nozone detect_rgb_all_frames.slurm   # only one model
# Before: copy tracking/rgb_all_frames.py into the YOLOv7 root; put rgb_all_pack/ and videos/ in $DATA.
# Output: runs/rgb_all/<scene>_<fused|nozone>.npz
#
#SBATCH --job-name=rgball
#SBATCH --array=0-5
#SBATCH --partition=gpuh200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.out
#SBATCH --error=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.err

set -euo pipefail

SCENES=(1_l-l-l 2_l-h-l 3_m-h-h 4_m-m-h 5_h-l-h 6_h-h-h)
SCENE="${SCENES[$SLURM_ARRAY_TASK_ID]}"
ONLY="${ONLY:-}"
NAMES=(fused nozone); [ -z "$ONLY" ] || NAMES=("$ONLY")
DATA=${PALMA_ROOT:-/scratch/tmp/$USER}/data
OUT=${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7/runs/rgb_all
echo "scene : $SCENE   models: ${NAMES[*]}"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

# Preflight
[ -f tracking/rgb_all_frames.py ] || { echo "tracking/rgb_all_frames.py missing in $(pwd)" >&2; exit 1; }
for f in "$DATA/rgb_all_pack/grid.npz" "$DATA/rgb_all_pack/${SCENE}_zone.npz" "$DATA/videos/${SCENE}_rgb.mp4" \
         "runs/train/m3d_${SCENE}_A/weights/last.pt" "runs/train/m3_${SCENE}_nozone/weights/last.pt"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
for name in "${NAMES[@]}"; do
  [ ! -e "$OUT/${SCENE}_${name}.npz" ] || { echo "$OUT/${SCENE}_${name}.npz exists -- remove it first" >&2; exit 1; }
done
python3 -c "import cv2; print('cv2', cv2.__version__)"

srun python3 tracking/rgb_all_frames.py \
  --scene "$SCENE" \
  --pack "$DATA/rgb_all_pack" \
  --video-dir "$DATA/videos" \
  --check-dir "$DATA/insect_dataset_m3d/A/images/all" \
  --out "$OUT" \
  --workers 14 --batch-size 8 --device cuda:0 ${ONLY:+--only "$ONLY"}
