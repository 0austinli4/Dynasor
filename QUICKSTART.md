# Dynasor-vLLM Quick Start: Early Stopping (3, 64)

## TL;DR

Run math benchmarks with dynasor-vllm using early stopping:
- **3 consistent answers** required before exit
- Check every **64 tokens**

---

## Option 1: SLURM (One Command)

```bash
# Submit job - server + benchmark in one
sbatch slurm_dynasor_benchmark.sh
```

**Monitor:**
```bash
tail -f logs/dynasor_bench_*.out
```

**Edit Settings:** Open `slurm_dynasor_benchmark.sh` and modify:
```bash
CERTAINTY_WINDOW=3      # Change to 2 (aggressive) or 5 (conservative)
TOKEN_INTERVAL=64       # Change to 32 (frequent) or 128 (less frequent)
DATASET="math500"       # Or "aime24", "amc23"
START_IDX=0
END_IDX=500
```

---

## Option 2: Interactive

```bash
# Terminal 1: Start server (keep running)
dynasor-vllm \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --enable-prefix-caching \
    --port 8000

# Terminal 2: Test (30 seconds)
python test_dynasor_server.py

# Terminal 3: Run benchmark
python benchmark_adaptive_compute.py \
    --dataset math500 \
    --certainty-window 3 \
    --token-interval 64 \
    --start 0 \
    --end 100
```

---

## What the Parameters Mean

### Certainty Window (3)
- Number of consecutive probes that must return the **same answer**
- Higher = more conservative, better accuracy
- Lower = more aggressive, more token savings

### Token Interval (64)
- How many tokens to generate **between checks**
- Higher = less probe overhead, less responsive
- Lower = more checks, more responsive but more overhead

### Combinations

| Setting | Certainty Window | Token Interval | Characteristics |
|---------|------------------|----------------|-----------------|
| **Aggressive** | 2 | 32 | Max token savings, may exit early |
| **Balanced (Default)** | 3 | 64 | Good savings, reliable |
| **Conservative** | 5 | 128 | Minimal early exits, highest quality |

---

## Files You Can Use

1. **`slurm_dynasor_benchmark.sh`** - Complete SLURM job
2. **`benchmark_adaptive_compute.py`** - Standalone benchmark script
3. **`test_dynasor_server.py`** - Quick server test
4. **`BENCHMARK_GUIDE.md`** - Complete documentation

---

## Expected Results (math500)

With certainty_window=3, token_interval=64:

```
Accuracy: ~85-90% (same as baseline)
Avg Tokens: ~450 tokens/problem (vs ~600 baseline)
Token Savings: ~25-30%
Runtime: ~30-45 minutes for 500 problems (A100)
```

---

## Quick Troubleshooting

**Server won't start?**
```bash
# Check GPU
nvidia-smi

# Try different port
dynasor-vllm --model MODEL --port 8001
```

**Connection errors?**
```bash
# Test server
curl http://localhost:8000/health
python test_dynasor_server.py
```

**Out of memory?**
```bash
dynasor-vllm --model MODEL --gpu-memory-utilization 0.7
```

**Too slow?**
```bash
# MUST enable prefix caching for good performance!
dynasor-vllm --model MODEL --enable-prefix-caching
```

---

## Next Steps

1. **Start with small test:** `--start 0 --end 10`
2. **Verify results look good**
3. **Run full benchmark:** `--start 0 --end 500`
4. **Compare with baseline:** `--disable-adaptive`

---

See **BENCHMARK_GUIDE.md** for complete documentation!
