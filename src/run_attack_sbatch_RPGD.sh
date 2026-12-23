#!/bin/bash
#SBATCH --job-name=mig_normal
#SBATCH --output=logs/normal_%j.out
#SBATCH --error=logs/normal_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4      # Tối đa 16 CPU
#SBATCH --mem=4G               # Tối đa 72 GB RAM
#SBATCH --time=72:00:00        # Tối đa 3 ngày (72:00:00)
#SBATCH --gres=gpu:2g.35gb:1


nvidia-smi -L


# ============================ Conda env ========================================
source /datastore/khoatn/miniconda3/etc/profile.d/conda.sh
conda activate KBS_SSL
cd /datastore/khoatn/Gradient_based_ES_for_Attack_MedVLM
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-job$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-job$SLURM_JOB_ID

rm -rf $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY


# =========================================================
# CHẠY CODE
# =========================================================


python main_attack.py \
    --dataset_name rsna \
    --model_name medclip \
    --index_path evaluate_result/medclip_ssl_scratch_at.txt \
    --attacker_name PGD_RR \
    --epsilon 0.03 \
    --norm linf \
    --PGD_steps 100 \
    --alpha 0.01 \
    --mode post_transform \                                                                                                             
    --mode_pretrained scratch++ \
    --out_dir /datastore/hoangln/KBS/attack_results \
    --num_restart 5

python main_attack.py \
    --dataset_name rsna \
    --model_name medclip \
    --index_path evaluate_result/medclip_ssl_scratch_at.txt \
    --attacker_name PGD_RR \
    --epsilon 0.03 \
    --norm linf \
    --PGD_steps 100 \
    --alpha 0.01 \
    --mode pre_transform \
    --mode_pretrained scratch++ \
    --out_dir /datastore/hoangln/KBS/attack_results \
    --num_restart 5
