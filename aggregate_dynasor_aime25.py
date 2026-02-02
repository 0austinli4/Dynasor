#!/usr/bin/env python3
"""Aggregate Dynasor AIME25 batch results with updated batch 1 data."""

import json
import os


def aggregate_aime25_dynasor():
    """Aggregate AIME25 Dynasor results."""

    # Manual data entry with new batch 1 results
    batch_data = [
        {
            'batch_name': 'dynasor_batch1',
            'accuracy': 0.50,  # NEW DATA from latest run
            'avg_tokens': 3494.3,  # NEW DATA from latest run
            'num_problems': 6,
            'start_index': 0,
            'avg_latency': 56.44  # NEW DATA from latest run
        },
        {
            'batch_name': 'dynasor_batch2',
            'accuracy': 0.20,
            'avg_tokens': 9158.0,
            'num_problems': 6,
            'start_index': 6,
            'avg_latency': None
        },
        {
            'batch_name': 'dynasor_batch3',
            'accuracy': 0.333,
            'avg_tokens': 6318.2,
            'num_problems': 6,
            'start_index': 12,
            'avg_latency': None
        },
        {
            'batch_name': 'dynasor_batch4',
            'accuracy': 0.333,
            'avg_tokens': 5132.5,
            'num_problems': 6,
            'start_index': 18,
            'avg_latency': None
        },
        {
            'batch_name': 'dynasor_batch5',
            'accuracy': 0.50,
            'avg_tokens': 7736.0,
            'num_problems': 6,
            'start_index': 24,
            'avg_latency': None
        }
    ]

    print("="*60)
    print("AIME25 DYNASOR AGGREGATION (with NEW batch 1 data)")
    print("="*60)

    for batch in batch_data:
        print(f"\n{batch['batch_name']}:")
        print(f"  Accuracy: {batch['accuracy']:.1%}")
        print(f"  Avg Tokens: {batch['avg_tokens']:.1f}")
        print(f"  Num Problems: {batch['num_problems']}")
        if batch['avg_latency']:
            print(f"  Avg Latency: {batch['avg_latency']:.2f}s")

    # Calculate combined metrics
    total_problems = sum(b['num_problems'] for b in batch_data)

    # Weighted average for accuracy
    total_correct = sum(b['accuracy'] * b['num_problems'] for b in batch_data)
    combined_accuracy = total_correct / total_problems

    # Weighted average for tokens
    total_tokens = sum(b['avg_tokens'] * b['num_problems'] for b in batch_data)
    combined_avg_tokens = total_tokens / total_problems

    # Latency (only where available)
    latencies = [b['avg_latency'] for b in batch_data if b['avg_latency'] is not None]
    combined_avg_latency = sum(latencies) / len(latencies) if latencies else None

    combined_metrics = {
        'accuracy': combined_accuracy,
        'avg_tokens': combined_avg_tokens,
        'avg_latency': combined_avg_latency,
        'total_problems': total_problems,
        'num_batches': len(batch_data),
        'batches': batch_data
    }

    # Create output directory
    output_dir = "/home/al2926/benchmark/results/AIME25/dynasor_combined"
    os.makedirs(output_dir, exist_ok=True)

    # Save combined metrics
    metrics_file = os.path.join(output_dir, 'dynasor_combined_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(combined_metrics, f, indent=2)

    print("\n" + "="*60)
    print("COMBINED AIME25 DYNASOR METRICS")
    print("="*60)
    print(f"Total Problems: {total_problems}")
    print(f"Number of Batches: {len(batch_data)}")
    print(f"Combined Accuracy: {combined_accuracy:.2%}")
    print(f"Combined Avg Tokens: {combined_avg_tokens:.1f}")
    print(f"Total Tokens Used: {total_tokens:.0f}")
    if combined_avg_latency:
        print(f"Avg Latency (batch 1): {combined_avg_latency:.2f}s")
    print("="*60)
    print(f"\n✅ Results saved to: {metrics_file}")

    # Compare with baseline
    print("\n" + "="*60)
    print("COMPARISON: Baseline CoT vs Dynasor (AIME25)")
    print("="*60)
    baseline_accuracy = 0.4667  # From baseline_cot_combined
    baseline_tokens = 18472.6

    accuracy_diff = combined_accuracy - baseline_accuracy
    token_reduction = (baseline_tokens - combined_avg_tokens) / baseline_tokens * 100

    print(f"Baseline CoT:  Accuracy={baseline_accuracy:.1%}, Avg Tokens={baseline_tokens:.1f}")
    print(f"Dynasor:       Accuracy={combined_accuracy:.1%}, Avg Tokens={combined_avg_tokens:.1f}")
    print(f"\nAccuracy Change: {accuracy_diff:+.1%}")
    print(f"Token Reduction: {token_reduction:.1f}%")
    print("="*60)


if __name__ == "__main__":
    aggregate_aime25_dynasor()
