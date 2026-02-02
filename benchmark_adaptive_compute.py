#!/usr/bin/env python3
"""
Benchmark script for Dynasor-vLLM with adaptive compute
Supports early stopping with configurable certainty_window and token_interval
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import openai
from tqdm import tqdm

# Note: No need to add benchmark directory to path anymore
# The dynasor.utils module now correctly resolves dataset paths

from dynasor.utils import load_dataset, save_jsonl
from dynasor.core.evaluator import extract_answer, strip_string, math_equal


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Dynasor-vLLM with adaptive compute"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Model name",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="math500",
        choices=["aime24", "amc23", "math500"],
        help="Dataset to benchmark",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="Start index of problems"
    )
    parser.add_argument(
        "--end", type=int, default=None, help="End index of problems (None = all)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=8192, help="Maximum tokens per generation"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p", type=float, default=0.95, help="Top-p sampling"
    )
    parser.add_argument(
        "--certainty-window",
        type=int,
        default=3,
        help="Number of consistent answers required for early exit",
    )
    parser.add_argument(
        "--token-interval",
        type=int,
        default=64,
        help="Tokens between certainty checks",
    )
    parser.add_argument(
        "--probe-text",
        type=str,
        default="... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{",
        help="Probe text for answer extraction",
    )
    parser.add_argument(
        "--probe-text-end",
        type=str,
        default="} \\]",
        help="Probe text ending",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of dynasor-vllm server",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="dummy-key",
        help="API key",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: auto-generated)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode (shows generation in real-time)",
    )
    parser.add_argument(
        "--disable-adaptive",
        action="store_true",
        help="Disable adaptive compute (baseline comparison)",
    )

    return parser.parse_args()


def format_prompt(problem, model_name):
    """Format prompt based on model"""
    if "DeepSeek-R1" in model_name:
        return f"<｜User｜>{problem}<｜Assistant｜>"
    elif "Qwen2.5-Math" in model_name:
        return (
            "<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
            f"<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"
        )
    else:
        return f"<｜User｜>{problem}<｜Assistant｜>"


def run_benchmark(args):
    """Run benchmark with given configuration"""

    # Initialize client
    client = openai.OpenAI(
        api_key=args.api_key,
        base_url=f"{args.url}/v1",
    )

    # Setup output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = "baseline" if args.disable_adaptive else f"cw{args.certainty_window}_ti{args.token_interval}"
        args.output_dir = f"benchmark_results/{mode}_{args.dataset}_{timestamp}"

    os.makedirs(args.output_dir, exist_ok=True)

    # Save configuration
    config = vars(args).copy()
    with open(f"{args.output_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    data = load_dataset(args.dataset)
    print(f"Loaded {len(data)} problems")

    # Determine end index
    end_idx = args.end if args.end is not None else len(data)
    end_idx = min(end_idx, len(data))

    # Results storage
    results = []

    # Run benchmark
    print(f"\nRunning benchmark from {args.start} to {end_idx}...")
    print(f"Adaptive Compute: {'DISABLED' if args.disable_adaptive else f'ENABLED (CW={args.certainty_window}, TI={args.token_interval})'}")
    print(f"Output: {args.output_dir}\n")

    for idx in tqdm(range(args.start, end_idx), desc="Problems"):
        item = data[idx]
        problem = item["problem"].strip()
        answer = strip_string(item["answer"])

        prompt = format_prompt(problem, args.model)

        try:
            # Prepare request parameters
            request_params = {
                "model": args.model,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "stream": args.stream,
            }

            # Add adaptive compute if enabled
            if not args.disable_adaptive:
                request_params["extra_body"] = {
                    "adaptive_compute": {
                        "mode": "prompting",
                        "probe_text": args.probe_text,
                        "probe_text_end": args.probe_text_end,
                        "certainty_window": args.certainty_window,
                        "token_interval": args.token_interval,
                    }
                }

            # Generate
            # Note: Adaptive compute always requires streaming mode
            if args.stream or not args.disable_adaptive:
                completion_text = ""
                request_params["stream"] = True  # Force streaming for adaptive compute
                response = client.completions.create(**request_params)
                for chunk in response:
                    if chunk.choices[0].text:
                        completion_text += chunk.choices[0].text
                        if idx < 3:  # Show first few problems
                            print(chunk.choices[0].text, end="", flush=True)
                finish_reason = chunk.choices[0].finish_reason
            else:
                response = client.completions.create(**request_params)
                completion_text = response.choices[0].text
                finish_reason = response.choices[0].finish_reason

            # Extract answer
            predicted = extract_answer(prompt + completion_text, args.dataset)
            is_correct = math_equal(predicted, answer)

            # Count tokens - use actual count from response if available, else estimate
            if hasattr(response, 'usage') and response.usage is not None:
                tokens_used = response.usage.completion_tokens
            else:
                # For streaming, chunk doesn't have usage, so estimate
                tokens_used = len(completion_text.split()) * 1.3  # rough estimate for subword tokens

            result = {
                "problem_id": idx,
                "problem": problem,
                "target_answer": answer,
                "predicted_answer": predicted,
                "is_correct": is_correct,
                "finish_reason": finish_reason,
                "tokens_used": tokens_used,
                "completion": completion_text,
            }

            results.append(result)

            # Show progress for first few problems
            if idx < args.start + 3:
                print(f"\n{'='*80}")
                print(f"Problem {idx}")
                print(f"Target: {answer}")
                print(f"Predicted: {predicted}")
                print(f"Correct: {is_correct}")
                print(f"Tokens: {tokens_used}")
                print(f"{'='*80}\n")

            # Save intermediate results every 10 problems
            if (idx - args.start + 1) % 10 == 0:
                save_jsonl(results, f"{args.output_dir}/results_partial.jsonl")

        except Exception as e:
            print(f"\nERROR on problem {idx}: {e}")
            results.append({
                "problem_id": idx,
                "problem": problem,
                "target_answer": answer,
                "error": str(e),
            })

    # Save final results
    save_jsonl(results, f"{args.output_dir}/results_final.jsonl")

    # Calculate statistics
    correct = sum(1 for r in results if r.get("is_correct", False))
    total = len([r for r in results if "error" not in r])
    errors = len([r for r in results if "error" in r])
    accuracy = correct / total if total > 0 else 0
    avg_tokens = sum(r.get("tokens_used", 0) for r in results if "error" not in r) / total if total > 0 else 0

    stats = {
        "dataset": args.dataset,
        "model": args.model,
        "adaptive_compute": not args.disable_adaptive,
        "certainty_window": args.certainty_window if not args.disable_adaptive else None,
        "token_interval": args.token_interval if not args.disable_adaptive else None,
        "total_problems": len(results),
        "successful": total,
        "errors": errors,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "avg_tokens_used": avg_tokens,
    }

    with open(f"{args.output_dir}/statistics.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Print summary
    print(f"\n{'='*80}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*80}")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Adaptive Compute: {'DISABLED' if args.disable_adaptive else f'ENABLED (CW={args.certainty_window}, TI={args.token_interval})'}")
    print(f"\nResults:")
    print(f"  Total Problems: {len(results)}")
    print(f"  Successful: {total}")
    print(f"  Errors: {errors}")
    print(f"  Correct: {correct}")
    print(f"  Accuracy: {accuracy:.2%}")
    print(f"  Avg Tokens: {avg_tokens:.1f}")
    print(f"\nOutput: {args.output_dir}")
    print(f"{'='*80}\n")

    return stats


def main():
    args = parse_args()

    try:
        stats = run_benchmark(args)
        return 0
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\nBenchmark failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
