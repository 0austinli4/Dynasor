# Dynasor-vLLM Benchmark Guide

Complete guide for running math benchmarks with Dynasor-vLLM using early stopping (3, 64).

## Quick Start

### Option 1: SLURM Job (Recommended for Clusters)

```bash
# Make script executable
chmod +x slurm_dynasor_benchmark.sh

# Create logs directory
mkdir -p logs

# Submit job
sbatch slurm_dynasor_benchmark.sh
```

### Option 2: Standalone Scripts (Interactive)

```bash
# Terminal 1: Start server
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --port 8000

# Terminal 2: Test server
python test_dynasor_server.py --url http://localhost:8000

# Terminal 3: Run benchmark
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --start 0 \
    --end 100 \
    --certainty-window 3 \
    --token-interval 64
```

---

## Configuration Options

### Early Stopping Parameters

The key parameters for early stopping are:

- **`--certainty-window 3`**: Requires **3 consecutive consistent answers** before early exit
- **`--token-interval 64`**: Checks for consistency every **64 tokens**

This means Dynasor will:
1. Generate 64 tokens
2. Send a probe to extract the current answer
3. Check if the last 3 answers are consistent
4. If yes → exit early
5. If no → generate another 64 tokens and repeat

### Adjusting Aggressiveness

**More Conservative** (fewer false exits, higher quality):
```bash
--certainty-window 5 --token-interval 128
```

**More Aggressive** (more token savings, potentially lower quality):
```bash
--certainty-window 2 --token-interval 32
```

**Standard Settings** (balanced):
```bash
--certainty-window 3 --token-interval 64  # Recommended
```

---

## Files Created

### 1. `slurm_dynasor_benchmark.sh`
**Complete SLURM job** that:
- Starts dynasor-vllm server
- Waits for server to be ready
- Runs benchmark with adaptive compute
- Cleans up on exit

**Key Configuration** (edit in script):
```bash
CERTAINTY_WINDOW=3
TOKEN_INTERVAL=64
DATASET="math500"  # Options: aime24, amc23, math500
START_IDX=0
END_IDX=500
```

**SLURM Resources** (adjust based on your needs):
```bash
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
```

### 2. `benchmark_adaptive_compute.py`
**Standalone Python benchmark script** with full control.

**Usage:**
```bash
python benchmark_adaptive_compute.py \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --dataset math500 \
    --start 0 \
    --end 100 \
    --certainty-window 3 \
    --token-interval 64 \
    --max-tokens 8192 \
    --temperature 0.6 \
    --top-p 0.95 \
    --url http://localhost:8000 \
    --output-dir my_results
```

**Baseline Comparison** (disable adaptive compute):
```bash
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --disable-adaptive \
    --output-dir baseline_results
```

### 3. `test_dynasor_server.py`
**Quick test script** to verify server is working.

**Usage:**
```bash
python test_dynasor_server.py --url http://localhost:8000
```

**Tests:**
1. Server health check
2. Baseline generation (no adaptive compute)
3. Adaptive compute generation
4. Streaming with adaptive compute

---

## Datasets

### Available Datasets

1. **math500** - 500 problems from MATH dataset (default)
   - Good balance of difficulty
   - Recommended for initial testing

2. **aime24** - American Invitational Mathematics Examination 2024
   - Very challenging problems
   - Smaller dataset (~30 problems)

3. **amc23** - American Mathematics Competitions 2023
   - Moderate difficulty
   - ~40 problems

### Dataset Format

Expected format in `benchmark/TokenDeprivation/data/`:
```json
{"problem": "Solve x^2 + 4x = 4", "answer": "-2 + 2\\sqrt{2}, -2 - 2\\sqrt{2}"}
```

---

## Output Structure

Benchmark results are saved to `benchmark_results/`:

```
benchmark_results/
└── cw3_ti64_math500_20250109_143022/
    ├── config.json              # Configuration used
    ├── results_partial.jsonl    # Intermediate results (saved every 10 problems)
    ├── results_final.jsonl      # Final results
    └── statistics.json          # Summary statistics
```

### Example Statistics Output

```json
{
  "dataset": "math500",
  "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
  "adaptive_compute": true,
  "certainty_window": 3,
  "token_interval": 64,
  "total_problems": 100,
  "successful": 98,
  "errors": 2,
  "correct": 85,
  "incorrect": 13,
  "accuracy": 0.867,
  "avg_tokens_used": 456.3
}
```

### Example Result Entry

```json
{
  "problem_id": 42,
  "problem": "Solve x^2 + 4x = 4",
  "target_answer": "-2+2\\sqrt{2}",
  "predicted_answer": "-2+2\\sqrt{2}",
  "is_correct": true,
  "finish_reason": "stop",
  "tokens_used": 342,
  "completion": "<full model response>"
}
```

---

## SLURM Setup Details

### Customizing the SLURM Script

Edit `slurm_dynasor_benchmark.sh`:

**1. Model Configuration:**
```bash
MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
# OR for larger model:
# MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
```

**2. Resource Allocation:**
```bash
#SBATCH --gres=gpu:1        # For 7B model
#SBATCH --gres=gpu:2        # For 14B model with tensor parallel
#SBATCH --mem=64G           # 7B model
#SBATCH --mem=128G          # 14B+ models
```

**3. Environment Setup:**
```bash
# Uncomment and adjust for your setup:
# source /path/to/your/venv/bin/activate
# OR
# conda activate your_env
```

**4. Server Configuration:**
```bash
# For multi-GPU:
--tensor-parallel-size 2    # Use 2 GPUs

# Memory optimization:
--gpu-memory-utilization 0.9  # Use 90% of GPU memory
--max-model-len 32768         # Max context length
```

### Monitoring Job

```bash
# Check job status
squeue -u $USER

# View live output
tail -f logs/dynasor_bench_<JOBID>.out

# View errors
tail -f logs/dynasor_bench_<JOBID>.err

# Cancel job if needed
scancel <JOBID>
```

---

## Performance Expectations

Based on the Dynasor paper results:

### Token Savings with (3, 64) Settings

**math500 dataset:**
- Average: ~25-30% token reduction
- Top 10% hardest problems: ~50% reduction
- Top 1% hardest problems: ~75% reduction

**Accuracy:**
- Should maintain baseline accuracy (within 1-2%)
- If accuracy drops significantly, increase certainty_window

### Throughput

**7B Model on A100:**
- ~10-15 problems/minute (depending on complexity)
- Full math500 (500 problems): ~30-45 minutes

**Expected Speedup:**
- Wall-clock time: ~1.2-1.5x faster (due to early stopping)
- Token savings: ~25-30% (as measured by generation length)

---

## Troubleshooting

### Server Won't Start

**Issue:** Server fails to initialize
```bash
# Check GPU availability
nvidia-smi

# Check port availability
lsof -i :8000

# Try different port
dynasor-vllm --model MODEL --port 8001
```

**Issue:** Out of memory
```bash
# Reduce GPU memory usage
dynasor-vllm --model MODEL --gpu-memory-utilization 0.7

# Or reduce max sequence length
dynasor-vllm --model MODEL --max-model-len 16384
```

### Benchmark Errors

**Issue:** Connection refused
```bash
# Verify server is running
curl http://localhost:8000/health

# Test with simple script
python test_dynasor_server.py
```

**Issue:** Slow performance
```bash
# Enable prefix caching (critical for probing!)
dynasor-vllm --model MODEL --enable-prefix-caching

# Check if probing is working
# Should see consistent answer extraction in logs
```

**Issue:** Low accuracy
```bash
# Increase certainty requirements
--certainty-window 5 --token-interval 128

# Or disable adaptive compute for baseline
--disable-adaptive
```

### SLURM Issues

**Issue:** Job gets killed
```bash
# Increase time limit
#SBATCH --time=48:00:00

# Increase memory
#SBATCH --mem=128G

# Check job status
scontrol show job <JOBID>
```

**Issue:** Module not found
```bash
# Ensure proper environment activation in script
# Add to slurm_dynasor_benchmark.sh:
module load cuda/12.1  # or your CUDA version
source /path/to/venv/bin/activate
```

---

## Advanced Usage

### Running Multiple Experiments

**Sweep over certainty windows:**
```bash
for cw in 2 3 5 8; do
    python benchmark_adaptive_compute.py \
        --certainty-window $cw \
        --token-interval 64 \
        --dataset math500 \
        --output-dir results_cw${cw}
done
```

**Sweep over token intervals:**
```bash
for ti in 32 64 128; do
    python benchmark_adaptive_compute.py \
        --certainty-window 3 \
        --token-interval $ti \
        --dataset math500 \
        --output-dir results_ti${ti}
done
```

### Custom Probe Text

If you want to experiment with different probe formats:

```bash
python benchmark_adaptive_compute.py \
    --probe-text "Based on my reasoning above, the answer is: \\boxed{" \
    --probe-text-end "}" \
    --certainty-window 3 \
    --token-interval 64
```

### Temperature Sensitivity

Test how temperature affects early stopping:

```bash
for temp in 0.0 0.3 0.6 0.9; do
    python benchmark_adaptive_compute.py \
        --temperature $temp \
        --certainty-window 3 \
        --token-interval 64 \
        --output-dir results_temp${temp}
done
```

---

## Comparing Results

### Baseline vs Adaptive

```bash
# Run baseline
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --disable-adaptive \
    --output-dir baseline

# Run with adaptive compute
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --certainty-window 3 \
    --token-interval 64 \
    --output-dir adaptive_cw3_ti64

# Compare statistics
cat baseline/statistics.json
cat adaptive_cw3_ti64/statistics.json
```

### Analysis Script

Create `compare_results.py`:
```python
import json
import sys

def load_stats(path):
    with open(f"{path}/statistics.json") as f:
        return json.load(f)

baseline = load_stats(sys.argv[1])
adaptive = load_stats(sys.argv[2])

print(f"Baseline Accuracy: {baseline['accuracy']:.2%}")
print(f"Adaptive Accuracy: {adaptive['accuracy']:.2%}")
print(f"Accuracy Delta: {adaptive['accuracy'] - baseline['accuracy']:.2%}")
print()
print(f"Baseline Avg Tokens: {baseline['avg_tokens_used']:.1f}")
print(f"Adaptive Avg Tokens: {adaptive['avg_tokens_used']:.1f}")
print(f"Token Savings: {(1 - adaptive['avg_tokens_used']/baseline['avg_tokens_used'])*100:.1f}%")
```

Usage:
```bash
python compare_results.py baseline adaptive_cw3_ti64
```

---

## Best Practices

### 1. Always Enable Prefix Caching
```bash
dynasor-vllm --model MODEL --enable-prefix-caching
```
Without it, probing will be extremely slow!

### 2. Start with Small Subset
```bash
# Test on 10 problems first
python benchmark_adaptive_compute.py --start 0 --end 10
```

### 3. Monitor First Few Problems
The benchmark script shows details for the first 3 problems. Watch for:
- Reasonable token counts
- Correct answer extraction
- No errors

### 4. Use Appropriate Certainty Settings
- **Math problems**: `--certainty-window 3 --token-interval 64`
- **Easier tasks**: `--certainty-window 2 --token-interval 32`
- **Critical tasks**: `--certainty-window 5 --token-interval 128`

### 5. Save Intermediate Results
The scripts automatically save partial results every 10 problems, so you can stop and resume if needed.

---

## Citation

If you use these benchmarks in your research:

```bibtex
@article{fu2024efficiently,
  title={Efficiently Serving LLM Reasoning Programs with Certaindex},
  author={Fu, Yichao and Chen, Junda and Zhu, Siqi and Fu, Zheyu and
          Dai, Zhongdongming and Qiao, Aurick and Zhang, Hao},
  journal={arXiv preprint arXiv:2412.20993},
  year={2024}
}
```

---

## Support

- Issues: [github.com/hao-ai-lab/Dynasor/issues](https://github.com/hao-ai-lab/Dynasor/issues)
- Documentation: See `CLAUDE.md` for detailed codebase documentation
- Paper: [arxiv.org/abs/2412.20993](https://arxiv.org/abs/2412.20993)

---

*Last Updated: 2025-12-09*
