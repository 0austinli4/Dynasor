#!/usr/bin/env python3
"""Aggregate Dynasor batch log files to compute combined metrics."""

import json
import re
import os
from pathlib import Path


def extract_metrics_from_log(log_file: str) -> dict:
    """Extract accuracy and avg tokens from a Dynasor log file."""
    with open(log_file, 'r') as f:
        content = f.read()

    # Extract accuracy (look for the final "Accuracy: X.X%")
    accuracy_matches = re.findall(r'Accuracy:\s+([\d.]+)%', content)
    if accuracy_matches:
        accuracy = float(accuracy_matches[-1]) / 100.0  # Convert to decimal
    else:
        accuracy = None

    # Extract avg tokens (look for the final "Avg Tokens: X.X")
    tokens_matches = re.findall(r'Avg Tokens:\s+([\d.]+)', content)
    if tokens_matches:
        avg_tokens = float(tokens_matches[-1])
    else:
        avg_tokens = None

    # Extract num problems
    problems_matches = re.findall(r'Num Problems:\s+(\d+)', content)
    if problems_matches:
        num_problems = int(problems_matches[0])
    else:
        num_problems = 100  # Default assumption

    # Extract start index
    start_matches = re.findall(r'Start Index:\s+(\d+)', content)
    if start_matches:
        start_index = int(start_matches[0])
    else:
        start_index = None

    return {
        'accuracy': accuracy,
        'avg_tokens': avg_tokens,
        'num_problems': num_problems,
        'start_index': start_index
    }


def aggregate_dynasor_logs(log_files: list, output_dir: str):
    """Aggregate metrics from multiple Dynasor log files."""
    all_metrics = []

    print("="*60)
    print("DYNASOR LOG AGGREGATION")
    print("="*60)

    for log_file in log_files:
        batch_name = os.path.basename(log_file).split('-')[0]
        metrics = extract_metrics_from_log(log_file)

        if metrics['accuracy'] is not None and metrics['avg_tokens'] is not None:
            all_metrics.append({
                'batch_name': batch_name,
                **metrics
            })
            print(f"\n{batch_name}:")
            print(f"  Accuracy: {metrics['accuracy']:.1%}")
            print(f"  Avg Tokens: {metrics['avg_tokens']:.1f}")
            print(f"  Num Problems: {metrics['num_problems']}")
            print(f"  Start Index: {metrics['start_index']}")
        else:
            print(f"\nWarning: Could not extract metrics from {log_file}")

    if not all_metrics:
        print("\nError: No metrics found in any log files")
        return

    # Calculate combined metrics
    total_problems = sum(m['num_problems'] for m in all_metrics)

    # Weighted average for accuracy (by number of problems)
    total_correct = sum(m['accuracy'] * m['num_problems'] for m in all_metrics)
    combined_accuracy = total_correct / total_problems

    # Weighted average for tokens (by number of problems)
    total_tokens = sum(m['avg_tokens'] * m['num_problems'] for m in all_metrics)
    combined_avg_tokens = total_tokens / total_problems

    combined_metrics = {
        'accuracy': combined_accuracy,
        'avg_tokens': combined_avg_tokens,
        'total_problems': total_problems,
        'num_batches': len(all_metrics),
        'batches': all_metrics
    }

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save combined metrics
    metrics_file = os.path.join(output_dir, 'dynasor_combined_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(combined_metrics, f, indent=2)

    print("\n" + "="*60)
    print("COMBINED DYNASOR METRICS")
    print("="*60)
    print(f"Total Problems: {total_problems}")
    print(f"Number of Batches: {len(all_metrics)}")
    print(f"Combined Accuracy: {combined_accuracy:.2%}")
    print(f"Combined Avg Tokens: {combined_avg_tokens:.1f}")
    print(f"Total Tokens Used: {total_tokens:.0f}")
    print("="*60)
    print(f"\n✅ Results saved to: {metrics_file}")


if __name__ == "__main__":
    log_files = [
        "/home/al2926/benchmark/results/GSM8K/slurm_logs/dynasor_batch1-3008739.out",
        "/home/al2926/benchmark/results/GSM8K/slurm_logs/dynasor_batch2-3008740.out",
        "/home/al2926/benchmark/results/GSM8K/slurm_logs/dynasor_batch3-3008741.out",
        "/home/al2926/benchmark/results/GSM8K/slurm_logs/dynasor_batch4-3008742.out",
        "/home/al2926/benchmark/results/GSM8K/slurm_logs/dynasor_batch5-3008743.out",
    ]

    output_dir = "/home/al2926/benchmark/results/GSM8K/dynasor_combined"

    aggregate_dynasor_logs(log_files, output_dir)
