#!/bin/bash
# As train_fused_yolov8l_zones_seeds.slurm (boxes B2), with zones from YOLOv8l DVS seeds 1 and 2.
# 36 jobs, index -> DVS seed = 1 + index / 18, scene = (index / 3) % 6, RGB seed offset = index % 3:
#   sbatch train_fused_yolov8l_dvs_seeds.slurm
# Dataset: zones/detector_zones.py yolov8l_d1 / yolov8l_d2. Run names m3v8d<k>_<scene>_B2[_s<offset>]. Restartable.
#
#SBATCH --job-name=m3v8dvs
#SBATCH --array=0-35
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
i=$SLURM_ARRAY_TASK_ID
DVS=$((1 + i / 18))
SCENE="${SCENES[$(((i / 3) % 6))]}"
LAB=B2
export SEED_OFFSET=$((i % 3))
SUFFIX=$([ "$SEED_OFFSET" -eq 0 ] && echo "" || echo "_s${SEED_OFFSET}")
RUN="m3v8d${DVS}_${SCENE}_${LAB}${SUFFIX}"
DATA_DIR=${PALMA_ROOT:-/scratch/tmp/$USER}/data/insect_dataset_m3v8d${DVS}
DATA="$DATA_DIR/folds/${SCENE}_${LAB}.yaml"
HYP="data/hyp.${RUN}.yaml"
TRAIN_DIR="runs/train/$RUN"
LAST="$TRAIN_DIR/weights/last.pt"

echo "run $RUN  DVS seed $DVS  RGB seed offset $SEED_OFFSET  (start $(date), restart count ${SLURM_RESTART_COUNT:-0})"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7

if [ -f "runs/test/$RUN/TEST_DONE" ]; then echo "RESULT $RUN already done"; exit 0; fi

# Preflight
python3 apply_zone_hooks.py --check
[ -f train_seed.py ] || { echo "train_seed.py missing in $(pwd)" >&2; exit 1; }
[ -f test_zone.py ] || { echo "test_zone.py missing in $(pwd)" >&2; exit 1; }
[ -f "$DATA" ] || { echo "$DATA missing -- rsync dataset_m3v8d${DVS} first" >&2; exit 1; }
first_img=$(head -1 "$DATA_DIR/folds/${SCENE}_${LAB}_train.txt")
[ -f "$first_img" ] || { echo "image missing: $first_img" >&2; exit 1; }
first_lbl=$(echo "$first_img" | sed 's#/images/#/labels/#; s#\.png$#.txt#')
[ -f "$first_lbl" ] || { echo "label missing: $first_lbl" >&2; exit 1; }
echo "train images: $(wc -l < "$DATA_DIR/folds/${SCENE}_${LAB}_train.txt"), test images: $(wc -l < "$DATA_DIR/folds/${SCENE}_${LAB}_test.txt")"

# hyp.scratch.p5 without colour augmentation; named after the run (not the job), so a
# resumed run finds it again
sed -E 's/^(hsv_[hsv]):[^#]*/\1: 0.0  /' data/hyp.scratch.p5.yaml > "$HYP"
grep -E '^hsv_' "$HYP"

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
    --hyp "$HYP" \
    --zone-mode off \
    --img-size 1600 1600 \
    --batch-size 8 \
    --epochs 50 \
    --workers 4 \
    --device 0 \
    --name "$RUN" \
    --project ${PALMA_ROOT:-/scratch/tmp/$USER}/yolov7/runs/train
  touch "$TRAIN_DIR/TRAINING_DONE"
fi

rm -rf "runs/test/$RUN"
srun python3 test_zone.py \
  --weights "$LAST" \
  --data "$DATA" \
  --zone-mode off \
  --img-size 1600 --batch-size 8 --device 0 \
  --name "$RUN"
touch "runs/test/$RUN/TEST_DONE"
echo "RESULT $RUN predictions $(ls "runs/test/$RUN/labels" | wc -l) files"

rm -f "$HYP"
