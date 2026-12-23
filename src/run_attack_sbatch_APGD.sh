#!/bin/bash
#SBATCH --job-name=apgd_attack
#SBATCH --output=logs/apgd_%j.out
#SBATCH --error=logs/apgd_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:2g.35gb:1

set -e
# Slurm runs a spool copy. Accept submissions from either the repository or src.
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}"
if [[ -f "$PROJECT_DIR/src/main_attack.py" ]]; then PROJECT_DIR="$PROJECT_DIR/src"; fi
cd -- "$PROJECT_DIR"
test -f main_attack.py || { echo "Set PROJECT_DIR to the repository or src directory" >&2; exit 1; }
OUTPUT_DIR="${OUTPUT_DIR:-attack_results}"
mkdir -p logs "$OUTPUT_DIR"
if [[ -n "${CONDA_SH:-}" ]]; then
    source "$CONDA_SH"
    conda activate "${CONDA_ENV:-KBS_SSL}"
fi
nvidia-smi -L

export CUDA_MPS_PIPE_DIRECTORY="/tmp/nvidia-mps-job${SLURM_JOB_ID}"
export CUDA_MPS_LOG_DIRECTORY="/tmp/nvidia-mps-log-job${SLURM_JOB_ID}"

rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

COMMON_ARGS=(
    --dataset_name rsna
    --model_name medclip
    --index_path evaluate_result/medclip_ssl_scratch_at.txt
    --attacker_name APGD
    --epsilon 0.03
    --norm linf
    --APGD_steps 100
    --n_restarts 1
    --eot_iter 1
    --rho 0.75
    --mode_pretrained "${MODE_PRETRAINED:-scratch++}"
    --out_dir "$OUTPUT_DIR"
    --seed 42
)

echo "========== POST-TRANSFORM =========="

python main_attack.py \
    "${COMMON_ARGS[@]}" \
    --mode post_transform

echo "========== PRE-TRANSFORM =========="

python main_attack.py \
    "${COMMON_ARGS[@]}" \
    --mode pre_transform

echo "========== ALL EXPERIMENTS COMPLETED =========="
