# Complete Setup and Run Guide for Dynasor Benchmarking

**Goal:** Run math benchmarks on dynasor-vllm with early stopping (certainty_window=3, token_interval=64)

---

## Step 1: Setup Environment (One Time)

```bash
cd /home/al2926/Dynasor

# Run the setup script
./setup_conda_env.sh
```

**What this does:**
- Creates `dynasor-benchmark` conda environment
- Installs PyTorch with CUDA 12.1
- Installs vLLM 0.6.6.post1
- Installs Dynasor and all dependencies
- Verifies everything works

**Time:** ~10-15 minutes

---

## Step 2: Verify Setup

```bash
# Activate environment
source activate_env.sh

# Run verification
./check_setup.sh
```

**Expected output:**
```
✓ Python found: Python 3.10.x
✓ GPU found: [Your GPU Model]
✓ PyTorch (2.x.x)
✓ vLLM (0.6.6.post1)
✓ dynasor installed
✓ math500 dataset (500 problems)
✓ All scripts present
```

---

## Step 3: Test Server (Recommended)

```bash
# Start server in background for testing
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-prefix-caching \
    --port 8000 &

# Wait a moment for server to start
sleep 30

# Run test
python test_dynasor_server.py

# Kill test server
pkill -f dynasor-vllm
```

**Expected:** All 4 tests pass ✓

---

## Step 4: Run Small Test Benchmark

Before running the full benchmark, test on 10 problems:

```bash
# The SLURM script is already configured for 10 problems (END_IDX=10)
sbatch slurm_dynasor_benchmark.sh
```

**Monitor:**
```bash
# Check job status
squeue -u $USER

# Watch output live
tail -f logs/dynasor_bench_*.out
```

**Expected runtime:** ~2-3 minutes

---

## Step 5: Review Test Results

```bash
# Check latest results directory
ls -lt benchmark_results/ | head -n 5

# View statistics
cat benchmark_results/dynasor_cw3_ti64_math500_*/statistics.json
```

**Expected output:**
```json
{
  "total_problems": 10,
  "correct": 8-9,
  "accuracy": 0.80-0.90,
  "avg_tokens_used": 400-500
}
```

---

## Step 6: Run Full Benchmark

If test looks good, run the full benchmark:

```bash
# Edit the SLURM script
nano slurm_dynasor_benchmark.sh

# Change this line:
END_IDX=10  # Change to 500 for full benchmark

# Save and exit (Ctrl+X, Y, Enter)

# Submit job
sbatch slurm_dynasor_benchmark.sh
```

**Expected runtime:** ~30-45 minutes for 500 problems

---

## Configuration Reference

### Current Settings (in SLURM script)

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `CERTAINTY_WINDOW` | 3 | Require 3 consistent answers before early exit |
| `TOKEN_INTERVAL` | 64 | Check every 64 tokens |
| `DATASET` | math500 | 500 math problems |
| `MAX_TOKENS` | 8192 | Maximum tokens per problem |
| `TEMPERATURE` | 0.6 | Sampling temperature |

### Adjusting Settings

Edit `slurm_dynasor_benchmark.sh`:

**More aggressive early stopping:**
```bash
CERTAINTY_WINDOW=2
TOKEN_INTERVAL=32
```

**More conservative (higher quality):**
```bash
CERTAINTY_WINDOW=5
TOKEN_INTERVAL=128
```

**Different dataset:**
```bash
DATASET="aime24"  # or "amc23"
```

---

## File Structure

```
/home/al2926/Dynasor/
├── setup_conda_env.sh           # One-time environment setup
├── activate_env.sh               # Quick activation (created by setup)
├── check_setup.sh                # Verify installation
├── test_dynasor_server.py        # Test server functionality
├── benchmark_adaptive_compute.py # Standalone benchmark script
├── slurm_dynasor_benchmark.sh   # Complete SLURM job
│
├── CONDA_SETUP.md               # Conda environment guide
├── BENCHMARK_GUIDE.md           # Detailed benchmark documentation
├── QUICKSTART.md                # Quick reference
├── SETUP_AND_RUN.md             # This file
│
├── logs/                        # SLURM output logs
│   └── dynasor_bench_*.{out,err}
│
└── benchmark_results/           # Benchmark outputs
    └── dynasor_cw3_ti64_math500_TIMESTAMP/
        ├── config.json
        ├── results_partial.jsonl
        ├── results_final.jsonl
        └── statistics.json
```

---

## Common Workflows

### Interactive Testing (No SLURM)

```bash
# Terminal 1: Start server
source activate_env.sh
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-prefix-caching \
    --port 8000

# Terminal 2: Run benchmark
source activate_env.sh
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --start 0 \
    --end 50 \
    --certainty-window 3 \
    --token-interval 64
```

### Baseline Comparison

```bash
# Run without adaptive compute
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --start 0 \
    --end 100 \
    --disable-adaptive \
    --output-dir baseline_results
```

### Parameter Sweep

```bash
# Test different certainty windows
for cw in 2 3 5; do
    # Edit SLURM script: CERTAINTY_WINDOW=$cw
    sbatch slurm_dynasor_benchmark.sh
done
```

---

## Monitoring Jobs

### Check Job Status
```bash
squeue -u al2926
```

### View Live Output
```bash
tail -f logs/dynasor_bench_*.out
```

### View Errors
```bash
tail -f logs/dynasor_bench_*.err
```

### Check Partial Results
```bash
# Count problems completed so far
wc -l benchmark_results/*/results_partial.jsonl
```

### Cancel Job
```bash
scancel <JOBID>
```

---

## Expected Results

### math500 dataset (500 problems)

**With certainty_window=3, token_interval=64:**

| Metric | Expected Value |
|--------|----------------|
| Accuracy | 85-90% |
| Avg Tokens | 400-500 |
| Token Savings | 25-30% vs baseline |
| Runtime (A100) | 30-45 minutes |

**Breakdown by difficulty:**
- Easy problems: ~50% token savings
- Medium problems: ~25% token savings
- Hard problems: ~15% token savings
- Overall: ~25-30% savings

---

## Troubleshooting

### Setup Issues

**Environment creation fails:**
```bash
# Check module availability
module avail anaconda
module avail cuda

# Try with different versions if needed
module load anaconda3/2024.10  # adjust as needed
```

**CUDA not available:**
```bash
# Verify GPU
nvidia-smi

# Check modules
module list

# Test in Python
python -c "import torch; print(torch.cuda.is_available())"
```

### Server Issues

**Server won't start:**
```bash
# Check if port is in use
lsof -i :8000

# Try different port
dynasor-vllm --port 8001

# Check GPU memory
nvidia-smi
```

**Out of memory:**
```bash
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --gpu-memory-utilization 0.7 \
    --max-model-len 16384
```

### Benchmark Issues

**Low accuracy (<80%):**
```bash
# Increase certainty requirements
CERTAINTY_WINDOW=5
TOKEN_INTERVAL=128

# Or disable adaptive compute to check baseline
python benchmark_adaptive_compute.py --disable-adaptive
```

**Slow performance:**
```bash
# Ensure prefix caching is enabled (critical!)
dynasor-vllm --enable-prefix-caching

# Check if probing is working
# Should see consistent token counts in output
```

**Job gets killed:**
```bash
# Increase resources in SLURM script:
#SBATCH --time=12:00:00    # More time
#SBATCH --mem-per-cpu=20G  # More memory
```

---

## Quick Commands Reference

```bash
# Setup (once)
./setup_conda_env.sh

# Activate (every session)
source activate_env.sh

# Verify
./check_setup.sh

# Test
python test_dynasor_server.py

# Small test run (10 problems)
sbatch slurm_dynasor_benchmark.sh

# Monitor
tail -f logs/dynasor_bench_*.out

# Check results
cat benchmark_results/*/statistics.json

# Full run (edit END_IDX=500 first)
sbatch slurm_dynasor_benchmark.sh
```

---

## Next Steps After First Run

1. **Analyze results:**
   ```bash
   cat benchmark_results/*/statistics.json
   ```

2. **Compare with baseline:**
   ```bash
   python benchmark_adaptive_compute.py --disable-adaptive --start 0 --end 100
   ```

3. **Experiment with parameters:**
   - Try different certainty windows (2, 3, 5)
   - Try different token intervals (32, 64, 128)
   - Test on different datasets (aime24, amc23)

4. **Visualize results:**
   ```bash
   # Use the post-process notebook
   jupyter notebook benchmark/TokenDeprivation/post_process.ipynb
   ```

---

## Getting Help

- **Setup issues:** See `CONDA_SETUP.md`
- **Benchmark details:** See `BENCHMARK_GUIDE.md`
- **Quick reference:** See `QUICKSTART.md`
- **Code documentation:** See `CLAUDE.md`

---

## Summary: Complete Workflow

```bash
# 1. Setup (once)
./setup_conda_env.sh

# 2. Test
source activate_env.sh
./check_setup.sh
python test_dynasor_server.py

# 3. Small test (10 problems)
sbatch slurm_dynasor_benchmark.sh
tail -f logs/dynasor_bench_*.out

# 4. Review test results
cat benchmark_results/*/statistics.json

# 5. Full run (edit END_IDX=500 in slurm script)
nano slurm_dynasor_benchmark.sh  # Change END_IDX to 500
sbatch slurm_dynasor_benchmark.sh

# 6. Wait for email notification and review results
```

**Total time:**
- Setup: 15 minutes
- Test: 5 minutes
- Full benchmark: 30-45 minutes

**You'll receive emails when:**
- Job starts
- Job completes

---

*Ready to start? Run: `./setup_conda_env.sh`*
