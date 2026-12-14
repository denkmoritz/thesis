#!/bin/bash
# As detect_rgb_all_frames.slurm with the seed-1 and seed-2 models (same images).
# 12 jobs, index -> scene = index / 2, seed = index % 2 + 1:
#   sbatch detect_rgb_all_frames_seeds.slurm
#   sbatch --export=ALL,ONLY=nozone detect_rgb_all_frames_seeds.slurm   # only one model
# Every job first checks that all 24 weight files exist.
# Output: runs/rgb_all/<scene>_<fused|nozone>_s<k>.npz
#
#SBATCH --job-name=rgballs
#SBATCH --array=0-11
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
SCENE="${SCENES[$((SLURM_ARRAY_TASK_ID / 2))]}"
SEED=$((SLURM_ARRAY_TASK_ID % 2 + 1))
ONLY="${ONLY:-}"
NAMES=(fused nozone); [ -z "$ONLY" ] || NAMES=("$ONLY")
DATA=${PALMA_ROOT:-/scratch/tmp/$USER}/data
OUT=${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7/runs/rgb_all
echo "scene : $SCENE   seed: $SEED   models: ${NAMES[*]}"

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

# Preflight (before modules and GPU work)
[ -f tracking/rgb_all_frames.py ] || { echo "tracking/rgb_all_frames.py missing in $(pwd)" >&2; exit 1; }
grep -q -- '--seed' tracking/rgb_all_frames.py || { echo "tracking/rgb_all_frames.py has no --seed -- copy the new version" >&2; exit 1; }
missing=0
for s in "${SCENES[@]}"; do
  for k in 1 2; do
    for f in "runs/train/m3d_${s}_A_s${k}/weights/last.pt" "runs/train/m3_${s}_nozone_s${k}/weights/last.pt"; do
      [ -f "$f" ] || { echo "missing weights: $f" >&2; missing=1; }
    done
  done
done
[ "$missing" = 0 ] || { echo "weights missing -- nothing run" >&2; exit 1; }
echo "all 24 weight files found"
for f in "$DATA/rgb_all_pack/grid.npz" "$DATA/rgb_all_pack/${SCENE}_zone.npz" "$DATA/videos/${SCENE}_rgb.mp4"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
for name in "${NAMES[@]}"; do
  [ ! -e "$OUT/${SCENE}_${name}_s${SEED}.npz" ] || { echo "$OUT/${SCENE}_${name}_s${SEED}.npz exists -- remove it first" >&2; exit 1; }
done

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

python3 -c "import cv2; print('cv2', cv2.__version__)"

srun python3 tracking/rgb_all_frames.py \
  --scene "$SCENE" \
  --seed "$SEED" \
  --pack "$DATA/rgb_all_pack" \
  --video-dir "$DATA/videos" \
  --check-dir "$DATA/insect_dataset_m3d/A/images/all" \
  --out "$OUT" \
  --workers 14 --batch-size 8 --device cuda:0 ${ONLY:+--only "$ONLY"}
