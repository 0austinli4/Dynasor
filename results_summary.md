# Benchmark Results Summary

## AIME25 Dataset (30 problems)

### Baseline CoT Combined Results
- **Accuracy:** 46.67% (14/30 correct)
- **Avg Tokens:** 18,472.6 tokens/problem
- **Total Tokens:** 554,177
- **Avg Latency:** 216.84s (~3.6 min/problem)

### Individual Baseline CoT Batches
| Batch | Accuracy | Avg Tokens | Notes |
|-------|----------|------------|-------|
| baseline_cot | 66.67% | 9,227 | Original 6 problems |
| baseline_cot_batch_6 | 33.33% | 19,219 | Problems 0-5 |
| baseline_cot_batch_12 | 50.00% | 23,034 | Problems 0-5 |
| baseline_cot_batch_18 | 50.00% | 12,362 | Problems 0-5 |
| baseline_cot_batch_24 | 33.33% | 28,519 | Problems 0-5 |
| **Combined (30 total)** | **46.67%** | **18,472** | **All batches** |

---

## GSM8K Dataset (500 problems)

### Dynasor Combined Results (from logs)
- **Combined Accuracy:** 86.40% (432/500 correct)
- **Combined Avg Tokens:** 370.1 tokens/problem
- **Total Tokens Used:** 185,050
- **Number of Batches:** 5

### Individual Dynasor Batches
| Batch | Problems | Accuracy | Avg Tokens |
|-------|----------|----------|------------|
| dynasor_batch1 | 100 (0-99) | 92.0% | 356.5 |
| dynasor_batch2 | 100 (100-199) | 87.0% | 344.4 |
| dynasor_batch3 | 100 (200-299) | 89.0% | 396.8 |
| dynasor_batch4 | 100 (300-399) | 77.0% | 393.2 |
| dynasor_batch5 | 100 (400-499) | 87.0% | 359.6 |
| **Combined (500 total)** | **86.40%** | **370.1** |

### GSM8K: Baseline CoT vs Dynasor Comparison
| Metric | Baseline CoT | Dynasor | Token Savings |
|--------|--------------|---------|---------------|
| Accuracy | 90.6% | 86.4% | -4.2% |
| Avg Tokens | 917.2 | 370.1 | **59.7%** ↓ |
| Avg Latency | 11.93s | 8.51s | **28.7%** ↓ |

**Key Insight:** Dynasor achieves a **59.7% token reduction** on GSM8K with only a 4.2% accuracy drop.

---

## Other Datasets (from aggregate script)

### MathBench-Arithmetic
| Strategy | Accuracy | Avg Tokens |
|----------|----------|------------|
| Baseline CoT | 71.0% | 1,726 |
| Dynasor | 51.3% | 183 |
| Efficient α=0.0 | 75.3% | 1,548 |
| Efficient α=0.2 | 72.7% | 1,076 |
| Efficient α=0.4 | 71.3% | 1,238 |

### MathBench-College
| Strategy | Accuracy | Avg Tokens |
|----------|----------|------------|
| Baseline CoT | 100.0% | 1,860 |
| Router τ=0.5 | 100.0% | 1,878 |
| Router BERT τ=0.8 | 98.0% | 1,832 |
| Efficient α=0.2 | 96.7% | 1,470 |
| Efficient α=0.4 | 94.7% | 1,413 |
| Dynasor | 64.0% | 764 |

### MathBench-High
| Strategy | Accuracy | Avg Tokens |
|----------|----------|------------|
| Efficient α=0.4 | 98.7% | 1,138 |
| Efficient α=0.2 | 98.0% | 1,188 |
| Baseline CoT | 97.3% | 1,561 |
| Router τ=0.5 | 97.3% | 1,561 |
| Efficient α=0.0 | 96.0% | 1,389 |
| Dynasor | 60.7% | 575 |

### MathBench-Middle
| Strategy | Accuracy | Avg Tokens |
|----------|----------|------------|
| Efficient α=0.2 | 98.0% | 1,175 |
| Efficient α=0.4 | 98.0% | 1,121 |
| Baseline CoT | 90.7% | 1,515 |
| Router τ=0.5 | 90.7% | 1,515 |
| Efficient α=0.0 | 88.0% | 1,405 |
| Dynasor | 47.3% | 529 |

---

## Overall Analysis

### Token Efficiency Across Datasets

**GSM8K (Best Dynasor Performance):**
- ✅ 59.7% token reduction
- ⚠️ 4.2% accuracy drop
- **Trade-off:** Excellent token savings with minimal accuracy loss

**AIME25 (Challenging Problems):**
- Baseline CoT Combined: 46.7% accuracy, 18,472 tokens
- High variance across batches (33%-67% accuracy)
- Complex mathematical reasoning required

**MathBench Series (Mixed Performance):**
- Dynasor shows significant token reduction but larger accuracy drops
- Efficient strategies (α=0.2, α=0.4) maintain better accuracy
- Router-based approaches competitive on some benchmarks

### Key Findings

1. **GSM8K Success:** Dynasor achieves strong token efficiency (59.7% reduction) with acceptable accuracy trade-off
2. **Dataset Dependency:** Performance varies significantly by dataset complexity
3. **AIME25 Challenges:** High token usage (18k avg) and lower accuracy (46.7%) indicate difficult problems
4. **Alternative Strategies:** Efficient α=0.2/0.4 often provide better accuracy-token balance than Dynasor

---

## Generated Files

1. **AIME25 Combined Results:**
   - `/home/al2926/benchmark/results/AIME25/baseline_cot_combined/results.jsonl`
   - `/home/al2926/benchmark/results/AIME25/baseline_cot_combined/metrics.json`

2. **GSM8K Dynasor Combined:**
   - `/home/al2926/benchmark/results/GSM8K/dynasor_combined/dynasor_combined_metrics.json`

3. **Aggregate Comparison:**
   - `/home/al2926/benchmark/results/results_comparison.json`
   - `/home/al2926/benchmark/results/results_comparison_simple.tex`
   - `/home/al2926/benchmark/results/results_latency.tex`
