#!/bin/bash
#SBATCH --job-name=dynasor-bench
#SBATCH --output=logs/dynasor_bench_%j.out
#SBATCH --error=logs/dynasor_bench_%j.err
#SBATCH --time=00:59:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=begin
#SBATCH --mail-type=end
#SBATCH --mail-user=al2926@princeton.edu

# ============================================================================
# Dynasor-vLLM Benchmark: Full AMC23 Dataset
# certainty_window=3, token_interval=64
# Dataset: AMC23 (40 problems)
# ============================================================================

set -e  # Exit on error

# Configuration
MODEL="/scratch/gpfs/WLLOYD/al2926/hf_models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DATASET="amc23"  # Options: aime24, amc23, math500
START_IDX=0
END_IDX=40  # Full AMC23 dataset (40 problems)
MAX_TOKENS=8192
TEMPERATURE=0.6
TOP_P=0.95

# Dynasor-vLLM server configuration
SERVER_PORT=8000
SERVER_HOST="0.0.0.0"

# Adaptive compute settings (3, 64)
CERTAINTY_WINDOW=3
TOKEN_INTERVAL=64
PROBE_TEXT="... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"
PROBE_TEXT_END="} \\]"

# Output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="benchmark_results/dynasor_cw${CERTAINTY_WINDOW}_ti${TOKEN_INTERVAL}_${DATASET}_${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"
mkdir -p logs

echo "=================================================="
echo "Dynasor-vLLM Benchmark"
echo "=================================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Model: ${MODEL}"
echo "Dataset: ${DATASET}"
echo "Certainty Window: ${CERTAINTY_WINDOW}"
echo "Token Interval: ${TOKEN_INTERVAL}"
echo "Output: ${OUTPUT_DIR}"
echo ""
echo "📋 Probe outputs will be in:"
echo "   logs/vllm_server_${SLURM_JOB_ID}.log"
echo "=================================================="

# Load modules and activate conda environment
echo "[$(date)] Loading modules and activating environment..."
module purge
module load anaconda3/2024.6
module load cudatoolkit/12.6
conda activate dynasor-benchmark

# Disable FlashInfer sampler (use PyTorch fallback)
# This fixes curand.h compilation issues on HPC clusters
export VLLM_USE_FLASHINFER_SAMPLER=0

# Fix MIG GPU issue: Set CUDA_VISIBLE_DEVICES to use the allocated GPU
# SLURM provides GPU via CUDA_VISIBLE_DEVICES, but if it's a MIG instance,
# we need to use device 0 (the allocated GPU from SLURM's perspective)
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES=0
elif [[ "$CUDA_VISIBLE_DEVICES" == *"MIG-"* ]]; then
    # If it's a MIG UUID, use device 0 instead
    echo "Detected MIG device: $CUDA_VISIBLE_DEVICES, using device 0"
    export CUDA_VISIBLE_DEVICES=0
fi

# Verify environment
echo "Python: $(python --version)"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "FlashInfer sampler disabled: VLLM_USE_FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"

# ============================================================================
# Step 1: Start dynasor-vllm server in background
# ============================================================================
echo "[$(date)] Starting dynasor-vllm server..."

export CUDA_VISIBLE_DEVICES
dynasor-vllm \
    --model "${MODEL}" \
    --port "${SERVER_PORT}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.8 \
    --enable-prefix-caching \
    --enforce-eager \
    > logs/vllm_server_${SLURM_JOB_ID}.log 2>&1 &

SERVER_PID=$!
echo "Server started with PID: ${SERVER_PID}"

# Function to cleanup on exit
cleanup() {
    echo "[$(date)] Cleaning up..."
    if ps -p ${SERVER_PID} > /dev/null; then
        echo "Killing server (PID: ${SERVER_PID})"
        kill -TERM ${SERVER_PID}
        wait ${SERVER_PID} 2>/dev/null || true
    fi
    echo "Cleanup complete"
}

# Register cleanup function
trap cleanup EXIT INT TERM

# ============================================================================
# Step 2: Wait for server to be ready
# ============================================================================
echo "[$(date)] Waiting for server to be ready..."
MAX_WAIT=300  # 5 minutes
WAIT_TIME=0
SERVER_URL="http://localhost:${SERVER_PORT}"

while ! curl -s "${SERVER_URL}/health" > /dev/null 2>&1; do
    sleep 5
    WAIT_TIME=$((WAIT_TIME + 5))
    if [ ${WAIT_TIME} -ge ${MAX_WAIT} ]; then
        echo "ERROR: Server failed to start within ${MAX_WAIT} seconds"
        exit 1
    fi
    echo "Waiting... (${WAIT_TIME}s)"
done

echo "[$(date)] Server is ready!"

# ============================================================================
# Step 3: Run benchmark with adaptive compute
# ============================================================================
echo "[$(date)] Running benchmark..."

python benchmark_adaptive_compute.py \
    --model "${MODEL}" \
    --dataset "${DATASET}" \
    --start ${START_IDX} \
    --end ${END_IDX} \
    --max-tokens ${MAX_TOKENS} \
    --temperature ${TEMPERATURE} \
    --top-p ${TOP_P} \
    --certainty-window ${CERTAINTY_WINDOW} \
    --token-interval ${TOKEN_INTERVAL} \
    --probe-text "${PROBE_TEXT}" \
    --probe-text-end "${PROBE_TEXT_END}" \
    --url "${SERVER_URL}" \
    --output-dir "${OUTPUT_DIR}"

BENCHMARK_EXIT_CODE=$?

# ============================================================================
# Step 4: Cleanup and exit
# ============================================================================
echo "[$(date)] Benchmark completed with exit code: ${BENCHMARK_EXIT_CODE}"
echo "Results saved to: ${OUTPUT_DIR}"

# Cleanup will be handled by the trap

exit ${BENCHMARK_EXIT_CODE}
