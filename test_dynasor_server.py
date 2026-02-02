#!/usr/bin/env python3
"""
Quick test script to verify dynasor-vllm server is working with adaptive compute
"""

import argparse
import openai
from rich import print


def test_server(url, certainty_window=3, token_interval=64):
    """Test server with a simple math problem"""

    print(f"\n[bold green]Testing Dynasor-vLLM Server[/bold green]")
    print(f"URL: {url}")
    print(f"Certainty Window: {certainty_window}")
    print(f"Token Interval: {token_interval}\n")

    client = openai.OpenAI(
        api_key="dummy-key",
        base_url=f"{url}/v1",
    )

    # Test 1: Check server health
    print("[bold blue]Test 1: Checking server health...[/bold blue]")
    try:
        models = client.models.list()
        model_list = [m.id for m in models.data]
        print(f"✓ Server is up! Available models: {model_list}")
        model = model_list[0] if model_list else "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    except Exception as e:
        print(f"✗ Server health check failed: {e}")
        return False

    # Test 2: Simple generation without adaptive compute
    print(f"\n[bold blue]Test 2: Simple generation (baseline)...[/bold blue]")
    test_problem = "What is 25 + 17?"
    prompt = f"<｜User｜>{test_problem}<｜Assistant｜>"

    try:
        response = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=100,
            temperature=0.0,
            stream=False,
        )
        completion = response.choices[0].text
        print(f"✓ Baseline generation works")
        print(f"Response preview: {completion[:200]}...")
    except Exception as e:
        print(f"✗ Baseline generation failed: {e}")
        return False

    # Test 3: Generation with adaptive compute
    print(f"\n[bold blue]Test 3: Generation with adaptive compute...[/bold blue]")
    test_problem = "Solve x^2 + 4x = 4"
    prompt = f"<｜User｜>{test_problem}<｜Assistant｜>"

    probe_text = "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"
    probe_text_end = "} \\]"

    try:
        response = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=2048,
            temperature=0.6,
            top_p=0.95,
            stream=False,
            extra_body={
                "adaptive_compute": {
                    "mode": "prompting",
                    "probe_text": probe_text,
                    "probe_text_end": probe_text_end,
                    "certainty_window": certainty_window,
                    "token_interval": token_interval,
                }
            }
        )
        completion = response.choices[0].text
        finish_reason = response.choices[0].finish_reason
        tokens = len(completion.split())

        print(f"✓ Adaptive compute generation works")
        print(f"Finish reason: {finish_reason}")
        print(f"Approximate tokens: {tokens}")
        print(f"\nFull response:")
        print("-" * 80)
        print(completion)
        print("-" * 80)

    except Exception as e:
        print(f"✗ Adaptive compute generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Test 4: Streaming with adaptive compute
    print(f"\n[bold blue]Test 4: Streaming with adaptive compute...[/bold blue]")
    test_problem = "What is 7 × 8?"
    prompt = f"<｜User｜>{test_problem}<｜Assistant｜>"

    try:
        response = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=1024,
            temperature=0.6,
            stream=True,
            extra_body={
                "adaptive_compute": {
                    "mode": "prompting",
                    "probe_text": probe_text,
                    "probe_text_end": probe_text_end,
                    "certainty_window": certainty_window,
                    "token_interval": token_interval,
                }
            }
        )

        print("✓ Streaming started. Response:")
        print("-" * 80)
        full_text = ""
        for chunk in response:
            if chunk.choices[0].text:
                text = chunk.choices[0].text
                full_text += text
                print(text, end="", flush=True)

        print("\n" + "-" * 80)
        print(f"✓ Streaming completed. Total tokens: ~{len(full_text.split())}")

    except Exception as e:
        print(f"✗ Streaming failed: {e}")
        return False

    print(f"\n[bold green]✓ All tests passed![/bold green]\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="Test dynasor-vllm server")
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the server",
    )
    parser.add_argument(
        "--certainty-window",
        type=int,
        default=3,
        help="Certainty window for adaptive compute",
    )
    parser.add_argument(
        "--token-interval",
        type=int,
        default=64,
        help="Token interval for adaptive compute",
    )

    args = parser.parse_args()

    success = test_server(args.url, args.certainty_window, args.token_interval)
    return 0 if success else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
