#!/bin/bash

# Parallel DCASE Evaluation Script (Adaptation Version) for SIREN Toolkit
# This script keeps the original run_all_dcase.sh unchanged and runs
# DCASE 2020-2025 with --enable_adaptation.
#
# Usage:
#   bash run_all_dcase_adaptation.sh <extractor_path> [dataset_root]
#
# Example:
#   bash run_all_dcase_adaptation.sh examples/echo_extractor.py /public/share/smiip/machine_signal_data

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash run_all_dcase_adaptation.sh <extractor_path> [dataset_root]"
    exit 1
fi

EXTRACTOR_PATH="$1"
DATASET_ROOT="${2:-/path/to/machine_signal_data}"

# Assign GPUs to each evaluation
declare -A GPU_ASSIGNMENTS=(
    ["2020"]="0"
    ["2021"]="1"
    ["2022"]="2"
    ["2023"]="3"
    ["2024"]="4"
    ["2025"]="5"
)

# Set your conda environment path
CONDA_ENV="/path/to/your/env"

# Adaptation defaults (can be overridden by env vars)
ADAPTATION_DIM="${ADAPTATION_DIM:-256}"
ADAPTATION_EPOCHS="${ADAPTATION_EPOCHS:-10}"
ADAPTATION_LR="${ADAPTATION_LR:-1e-3}"
ADAPTATION_WEIGHT_DECAY="${ADAPTATION_WEIGHT_DECAY:-1e-4}"
ADAPTATION_BATCH_SIZE="${ADAPTATION_BATCH_SIZE:-64}"

BASE_DIR="$(pwd)"
LOG_DIR="${BASE_DIR}/logs_adaptation"
mkdir -p "${LOG_DIR}"

for year in 2020 2021 2022 2023 2024 2025; do
    nohup bash -c "
        source ~/.bashrc
        conda activate ${CONDA_ENV}
        export CUDA_VISIBLE_DEVICES=${GPU_ASSIGNMENTS[$year]}
        cd ${BASE_DIR}
        echo 'DCASE ${year} adaptation evaluation started on GPU ${GPU_ASSIGNMENTS[$year]}'
        python evaluate_dcase.py \
            --extractor_path \"${EXTRACTOR_PATH}\" \
            --dataset_root \"${DATASET_ROOT}\" \
            --dcase_year ${year} \
            --enable_adaptation \
            --adaptation_dim ${ADAPTATION_DIM} \
            --adaptation_epochs ${ADAPTATION_EPOCHS} \
            --adaptation_lr ${ADAPTATION_LR} \
            --adaptation_weight_decay ${ADAPTATION_WEIGHT_DECAY} \
            --adaptation_batch_size ${ADAPTATION_BATCH_SIZE} \
            > ${LOG_DIR}/dcase_adaptation_${year}.log 2>&1
        echo 'DCASE ${year} adaptation evaluation completed on GPU ${GPU_ASSIGNMENTS[$year]}' >> ${LOG_DIR}/dcase_adaptation_${year}.log
    " &
done

show_status() {
    echo "=== DCASE Adaptation Evaluation Status ==="
    for year in 2020 2021 2022 2023 2024 2025; do
        if ps -ef | grep -v grep | grep -q "evaluate_dcase.py.*${EXTRACTOR_PATH}.*${year}.*--enable_adaptation"; then
            actual_pid=$(ps -ef | grep -v grep | grep "evaluate_dcase.py.*${EXTRACTOR_PATH}.*${year}.*--enable_adaptation" | awk '{print $2}' | head -1)
            echo "DCASE ${year}: Running (PID: ${actual_pid})"
        else
            log_file="${LOG_DIR}/dcase_adaptation_${year}.log"
            if [ -f "${log_file}" ]; then
                echo "DCASE ${year}: Completed"
            else
                echo "DCASE ${year}: Not started"
            fi
        fi
    done
    echo "=========================================="
}

show_gpu_usage() {
    echo "=== GPU Usage ==="
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | while IFS=',' read -r index name mem_used mem_total util; do
        echo "GPU ${index} (${name}): ${mem_used}MB/${mem_total}MB (${util}% util)"
    done
    echo "================="
}

while true; do
    show_status
    echo
    show_gpu_usage
    sleep 5
    clear
done

