#!/usr/bin/env python3
"""Combine multiple baseline_cot batch results into a single result."""

import json
import os
from pathlib import Path
from typing import List, Dict, Any
import numpy as np


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    results = []
    with open(file_path, 'r') as f:
        for line in f:
            results.append(json.loads(line))
    return results


def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """Save data to JSONL file."""
    with open(file_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate metrics from combined results."""
    total_count = len(results)
    correct_count = sum(1 for r in results if r.get('correct', False))
    accuracy = correct_count / total_count if total_count > 0 else 0.0

    # Token statistics
    tokens_list = [r.get('tokens', 0) for r in results]
    total_tokens = sum(tokens_list)
    avg_tokens = np.mean(tokens_list) if tokens_list else 0.0

    # Latency statistics
    latency_list = [r.get('latency', 0) for r in results if 'latency' in r]
    avg_latency = np.mean(latency_list) if latency_list else 0.0
    median_latency = np.median(latency_list) if latency_list else 0.0
    min_latency = np.min(latency_list) if latency_list else 0.0
    max_latency = np.max(latency_list) if latency_list else 0.0
    std_latency = np.std(latency_list) if latency_list else 0.0
    p95_latency = np.percentile(latency_list, 95) if latency_list else 0.0
    p99_latency = np.percentile(latency_list, 99) if latency_list else 0.0

    # Tokens per second
    tokens_per_second_list = [
        r.get('tokens', 0) / r.get('latency', 1)
        for r in results if r.get('latency', 0) > 0
    ]
    avg_tokens_per_second = np.mean(tokens_per_second_list) if tokens_per_second_list else 0.0
    median_tokens_per_second = np.median(tokens_per_second_list) if tokens_per_second_list else 0.0

    # Elapsed time (sum of all latencies)
    elapsed_time = sum(latency_list) if latency_list else 0.0
    problems_per_second = total_count / elapsed_time if elapsed_time > 0 else 0.0

    # Token efficiency (correct / total_tokens)
    token_efficiency = correct_count / total_tokens if total_tokens > 0 else 0.0

    return {
        "accuracy": accuracy,
        "total_tokens": total_tokens,
        "avg_tokens": avg_tokens,
        "token_efficiency": token_efficiency,
        "correct_count": correct_count,
        "total_count": total_count,
        "avg_latency": avg_latency,
        "median_latency": median_latency,
        "min_latency": min_latency,
        "max_latency": max_latency,
        "std_latency": std_latency,
        "p95_latency": p95_latency,
        "p99_latency": p99_latency,
        "avg_tokens_per_second": avg_tokens_per_second,
        "median_tokens_per_second": median_tokens_per_second,
        "elapsed_time": elapsed_time,
        "problems_per_second": problems_per_second
    }


def combine_results(batch_dirs: List[str], output_dir: str):
    """Combine results from multiple batch directories."""
    # Load all results and renumber problem_ids to avoid conflicts
    all_results = []
    current_id = 0

    for batch_dir in batch_dirs:
        results_file = os.path.join(batch_dir, 'results.jsonl')
        if os.path.exists(results_file):
            batch_results = load_jsonl(results_file)
            # Renumber problem_ids for this batch
            for result in batch_results:
                result['original_problem_id'] = result.get('problem_id', 0)
                result['problem_id'] = current_id
                result['batch_source'] = os.path.basename(batch_dir)
                current_id += 1
            all_results.extend(batch_results)
            print(f"Loaded {len(batch_results)} results from {batch_dir}")
        else:
            print(f"Warning: {results_file} not found")

    print(f"\nTotal results loaded: {len(all_results)}")

    # Already sorted by the renumbered problem_id
    # all_results.sort(key=lambda x: x.get('problem_id', 0))

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save combined results
    combined_results_file = os.path.join(output_dir, 'results.jsonl')
    save_jsonl(all_results, combined_results_file)
    print(f"Saved combined results to {combined_results_file}")

    # Calculate and save metrics
    metrics = calculate_metrics(all_results)
    metrics_file = os.path.join(output_dir, 'metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_file}")

    # Print summary
    print("\n" + "="*60)
    print("COMBINED METRICS SUMMARY")
    print("="*60)
    print(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct_count']}/{metrics['total_count']})")
    print(f"Total Tokens: {metrics['total_tokens']:,}")
    print(f"Avg Tokens per Problem: {metrics['avg_tokens']:.1f}")
    print(f"Token Efficiency: {metrics['token_efficiency']:.6f}")
    print(f"Avg Latency: {metrics['avg_latency']:.2f}s")
    print(f"Median Latency: {metrics['median_latency']:.2f}s")
    print(f"Avg Tokens/sec: {metrics['avg_tokens_per_second']:.2f}")
    print("="*60)


if __name__ == "__main__":
    batch_dirs = [
        "/home/al2926/benchmark/results/AIME25/baseline_cot",
        "/home/al2926/benchmark/results/AIME25/baseline_cot_batch_6",
        "/home/al2926/benchmark/results/AIME25/baseline_cot_batch_12",
        "/home/al2926/benchmark/results/AIME25/baseline_cot_batch_18",
        "/home/al2926/benchmark/results/AIME25/baseline_cot_batch_24",
    ]

    output_dir = "/home/al2926/benchmark/results/AIME25/baseline_cot_combined"

    combine_results(batch_dirs, output_dir)
