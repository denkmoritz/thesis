#!/bin/bash
# DVS detector with YOLOv8l and YOLO11l (train_dvs_ultralytics.py), 3 seeds, leave-one-scene-out.
# 36 jobs, index i -> model = i / 18 (0 yolov8l, 1 yolo11l), seed = (i / 6) % 3, scene = i % 6:
#   sbatch train_dvs_ultralytics.slurm
#   sbatch --partition=<requeue partition> --time=04:30:00 train_dvs_ultralytics.slurm   # restartable
#
#SBATCH --job-name=dvsu
#SBATCH --array=0-35
#SBATCH --partition=gpuh200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/tmp/%u/ultra/logs/%x_%A_%a.out
#SBATCH --error=/scratch/tmp/%u/ultra/logs/%x_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

MODELS=(yolov8l.pt yolo11l.pt)
SCENES=(1_l-l-l 2_l-h-l 3_m-h-h 4_m-m-h 5_h-l-h 6_h-h-h)
i=$SLURM_ARRAY_TASK_ID
MODEL="${MODELS[$((i / 18))]}"
SEED=$(((i / 6) % 3))
SCENE="${SCENES[$((i % 6))]}"
echo "model $MODEL  seed $SEED  left-out scene $SCENE  (start $(date), restart count ${SLURM_RESTART_COUNT:-0})"

module purge
module load palma/2024a
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load PyTorch/2.7.1-CUDA-12.6.0
source ${PALMA_ROOT:-/scratch/tmp/$USER}/ultra_venv/bin/activate

cd ${PALMA_ROOT:-/scratch/tmp/$USER}/ultra
[ -f "weights/$MODEL" ] || { echo "weights/$MODEL missing -- run the setup first" >&2; exit 1; }
[ -f f"{PALMA_DATA}/insect_dataset_dvs/folds/${SCENE}.yaml" ] || { echo "dataset_dvs missing" >&2; exit 1; }
[ -f f"{PALMA_DATA}/dvs_videos/${SCENE}_dvs.mp4" ] || { echo "DVS video missing" >&2; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
srun python3 train_dvs_ultralytics.py --model "$MODEL" --scene "$SCENE" --seed "$SEED"
