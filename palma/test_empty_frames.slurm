#!/bin/bash
# Trained fused detectors (3 seeds each) on the empty frames of experiments/empty_frames/build_dataset.py.
# 30 jobs, index -> type = index / 6, scene = index % 6;
# types: 0 nozone, 1 A, 2 B2 (zone zero), 3 m3v8 A, 4 m3v8 B2 (zone v8l).
#   sbatch test_empty_frames.slurm
# Output: runs/test/empty_<run>/labels. Restartable.
#
#SBATCH --job-name=empty
#SBATCH --array=0-29
#SBATCH --partition=gpuh200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.out
#SBATCH --error=/scratch/tmp/%u/yolov7/logs/%x_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

SCENES=(1_l-l-l 2_l-h-l 3_m-h-h 4_m-m-h 5_h-l-h 6_h-h-h)
PREFIX=(m3 m3 m3 m3v8 m3v8)
BOXES=(nozone A B2 A B2)
KIND=(zero zero zero v8l v8l)
i=$SLURM_ARRAY_TASK_ID
T=$((i / 6))
SCENE="${SCENES[$((i % 6))]}"
BASE="${PREFIX[$T]}_${SCENE}_${BOXES[$T]}"
DATA_DIR=${PALMA_ROOT:-/scratch/tmp/$USER}/data/insect_dataset_empty
DATA="$DATA_DIR/folds/${SCENE}_${KIND[$T]}.yaml"

echo "run type $T: $BASE (+ _s1, _s2) on empty frames, zone channel ${KIND[$T]}  (start $(date))"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

# Preflight: hooks, data, and all three weights before any GPU time is used
python3 apply_zone_hooks.py --check
[ -f test_zone.py ] || { echo "test_zone.py missing in $(pwd)" >&2; exit 1; }
[ -f "$DATA" ] || { echo "$DATA missing -- rsync dataset_empty first" >&2; exit 1; }
first_img=$(head -1 "$DATA_DIR/folds/${SCENE}_${KIND[$T]}_test.txt")
[ -f "$first_img" ] || { echo "image missing: $first_img" >&2; exit 1; }
for K in "" _s1 _s2; do
  [ -f "runs/train/${BASE}${K}/weights/last.pt" ] || { echo "weights missing: runs/train/${BASE}${K}/weights/last.pt" >&2; exit 1; }
done
echo "test images: $(wc -l < "$DATA_DIR/folds/${SCENE}_${KIND[$T]}_test.txt")"

for K in "" _s1 _s2; do
  RUN="${BASE}${K}"
  NAME="empty_${RUN}"
  if [ -f "runs/test/$NAME/TEST_DONE" ]; then echo "RESULT $NAME already done"; continue; fi
  rm -rf "runs/test/$NAME"
  srun python3 test_zone.py \
    --weights "runs/train/$RUN/weights/last.pt" \
    --data "$DATA" \
    --zone-mode off \
    --img-size 1600 --batch-size 8 --device 0 \
    --name "$NAME"
  touch "runs/test/$NAME/TEST_DONE"
  echo "RESULT $NAME predictions $(ls "runs/test/$NAME/labels" | wc -l) files"
done
