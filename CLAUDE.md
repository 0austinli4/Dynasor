# Dynasor Codebase Documentation

## Project Overview

**Dynasor** is a training-free, plug-and-play optimization tool for accelerating LLM reasoning models without requiring any fine-tuning. It was presented at NeurIPS 2025 and works as an extension to vLLM and SGLang inference engines.

### Key Innovation
Dynasor addresses the "self-doubt phenomenon" where reasoning models (like DeepSeek-R1) waste tokens by second-guessing themselves after reaching correct answers. It achieves:
- **29% average token reduction** across datasets (up to 81% for individual problems)
- **Maintains baseline accuracy** while significantly reducing computation
- **Zero latency overhead** on the critical reasoning path
- **No model modifications** required

### Research Paper
- **Title**: Efficiently Serving LLM Reasoning Programs with Certaindex
- **ArXiv**: [2412.20993](https://arxiv.org/abs/2412.20993)
- **Blog**: [https://hao-ai-lab.github.io/blogs/dynasor-cot/](https://hao-ai-lab.github.io/blogs/dynasor-cot/)

---

## Architecture

### Core Methodology

Dynasor employs three key mechanisms:

#### 1. Probe-In-The-Middle
Strategic interventions during generation to extract intermediate answers using carefully crafted prompts:
```
"... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"
```

This capitalizes on models reaching conclusions before completing full reasoning chains.

#### 2. Certainty Assessment
Dynamic monitoring at regular intervals (32, 64, 128 tokens) to:
- Extract and store current answers
- Detect consistent answers across multiple intervals
- Enable early termination when high certainty is detected

#### 3. Post-Generation Validation
Filters responses containing uncertainty markers:
- Words: "wait", "hold", "but", "okay", "no", "hmm"
- Creates comprehensive certainty metrics

### Certaindex Metric
A generalized certainty metric applicable across reasoning algorithms (Self-Consistency, Monte Carlo Tree Search) that leverages:
- Semantic entropy for answer consistency
- Reward model scores
- Dynamic resource allocation

---

## Directory Structure

```
Dynasor/
├── dynasor/                          # Main package
│   ├── __init__.py                   # Package initialization (empty)
│   ├── cli/                          # Command-line interfaces
│   │   ├── __init__.py
│   │   ├── chat.py                   # CLI chat interface (dynasor-chat)
│   │   ├── openai_server.py          # OpenAI-compatible API server (dynasor-openai)
│   │   ├── vllm_server.py            # vLLM native server (dynasor-vllm)
│   │   ├── sglang_server.py          # SGLang server adapter (dynasor-sglang)
│   │   ├── sglang_adapter.py         # SGLang integration
│   │   ├── serving_chat.py           # Chat completion handler
│   │   ├── serving_completion.py     # Completion handler with adaptive compute
│   │   └── utils.py                  # CLI utilities (cancellation support)
│   ├── core/                         # Core algorithms
│   │   ├── __init__.py
│   │   ├── cot.py                    # Chain-of-Thought optimization logic
│   │   ├── entropy.py                # Entropy-based certainty metrics
│   │   └── evaluator.py              # Math answer evaluation and comparison
│   ├── server/                       # Server components (empty)
│   │   └── __init__.py
│   └── utils.py                      # Utility functions (JSON I/O, dataset loading)
├── benchmark/                        # Benchmarking tools
│   └── TokenDeprivation/             # Token deprivation experiments
│       ├── clients.py                # Client implementations
│       ├── run.py                    # Experiment runner
│       ├── run.sh                    # Shell script for batch runs
│       ├── utils.py                  # Benchmark utilities
│       ├── post_process.ipynb        # Results visualization
│       └── data/                     # Test datasets
│           ├── aime24/
│           ├── amc23/
│           └── math500/
├── examples/                         # Usage examples
│   ├── client.py                     # Example client for dynasor-openai
│   └── client-vllm.py                # Example client for dynasor-vllm
├── docs/                             # Documentation
│   └── local.md                      # Local deployment guide
├── pyproject.toml                    # Package configuration
├── setup.cfg                         # Setup configuration
└── README.md                         # Project README

```

---

## Core Components

### 1. Core Logic (`dynasor/core/`)

#### `cot.py` - Chain-of-Thought Optimization
**Key Functions:**
- `effort_level(effort_level: str) -> tuple[int, int]`: Maps effort levels to (threshold, chunk_size)
  - "mild": (8, 64) - minimal optimization
  - "low": (5, 64)
  - "mid": (3, 64) - default
  - "high": (2, 64)
  - "crazy": (2, 32) - aggressive optimization

- `obtain_answer(s: str) -> str`: Extracts answers from probe responses by finding the first unpaired closing brace

- `openai_chat_completion_stream(...)`: Main streaming generation function with adaptive termination
  - Generates text in chunks
  - Sends probe queries at intervals
  - Monitors answer consistency
  - Triggers early termination when certainty threshold is met

**Adaptive Termination Logic:**
```python
if (not adaptive_end
    and eqaul_group(probe_answers[-threshold:])
    and count_not_empty(probe_answers[-threshold:]) == threshold
    and sum(probe_certain_count) == threshold):
    adaptive_end = True
```

#### `entropy.py` - Certainty Metrics
**Key Functions:**
- `entropy(Plist)`: Shannon entropy calculation
- `item_entropy(answers)`: Entropy over answer distribution
- `eqaul_group(answers)`: Checks if all answers are mathematically equivalent
- `count_not_empty(answers)`: Counts non-empty answers
- `majority_voting(answers)`: Selects most common answer
- `is_certain_answer(text, uncertain_words)`: Checks for uncertainty markers
- `should_early_exit(...)`: Determines if generation should terminate early

**Early Exit Conditions:**
1. Number of answers ≥ certainty threshold
2. No uncertain words in recent probes
3. All recent answers are consistent and non-empty

#### `evaluator.py` - Mathematical Answer Comparison
Adapted from Qwen2.5-Math project for robust mathematical equivalence checking.

**Key Functions:**
- `math_equal(prediction, reference)`: Comprehensive equality check
  - Numerical equality with tolerance
  - Symbolic equality using SymPy
  - Matrix/vector equality
  - LaTeX parsing and normalization

- `extract_answer(pred_str, data_name)`: Extracts answers from model outputs
- `strip_string(string)`: Normalizes mathematical expressions
- `symbolic_equal(a, b)`: Checks symbolic equivalence using SymPy

**Answer Formats Supported:**
- Boxed LaTeX: `\boxed{answer}`
- Natural language: "the answer is X"
- Multiple choice: A/B/C/D
- Numerical values with units

### 2. CLI Tools (`dynasor/cli/`)

#### `chat.py` - Interactive Chat Interface
**Class: `OpenAIChatClient`**
- Manages conversation history
- Formats messages for completion API
- Supports dynamic effort level adjustment
- Rich terminal output with Markdown rendering

**Usage:**
```bash
dynasor-chat --base-url http://localhost:8000/v1 --dynasor-saving-effort mid
```

#### `openai_server.py` - OpenAI-Compatible Proxy
**Class: `DynasorOpenAIClient`**
- Wraps vLLM OpenAI API with Dynasor optimization
- FastAPI server with CORS support
- Supports both `/v1/chat/completions` and `/v1/completions`
- Streaming and non-streaming responses

**Endpoints:**
- `GET /v1/models` - List available models
- `POST /v1/completions` - Completion endpoint
- `POST /v1/chat/completions` - Chat completion endpoint

**Custom Parameters:**
```python
{
    "adaptive_compute": {
        "probe_text": "... Oh, I suddenly got the answer...",
        "probe_text_end": "}\n\\]",
        "certainty_window": 2,
        "token_interval": 32
    }
}
```

#### `vllm_server.py` - vLLM Native Integration
Full vLLM OpenAI server with Dynasor extensions.

**Custom Serving Classes:**
- `OpenAIServingChat` (from `serving_chat.py`)
- `AdaptiveComputeOpenAIServingCompletion` (from `serving_completion.py`)

**Adaptive Compute Handler:**
- `handle_adaptive_compute(request, raw_request)`: Main async generator
  - Generates text in intervals
  - Sends probe queries
  - Monitors certainty
  - Early exits when confident

**Integration Points:**
- Lines 90-97: Imports Dynasor components
- Lines 407-511: Adaptive compute handler
- Lines 524-528: Adaptive compute detection in completions
- Lines 549-556: Adaptive compute detection in chat completions

#### `sglang_server.py` & `sglang_adapter.py` - SGLang Support
SGLang integration for alternative inference backend.

### 3. Server Components (`dynasor/cli/serving_*.py`)

#### `serving_chat.py` - OpenAIServingChat
Extended vLLM serving class with:
- `get_completion_prompt()`: Converts chat to completion format
- Integrates with vLLM's chat template system

#### `serving_completion.py` - AdaptiveComputeOpenAIServingCompletion
Custom completion handler that:
- Extends `OpenAIServingCompletion`
- Handles adaptive compute requests
- Manages streaming with early termination

---

## Key Algorithms

### Algorithm 1: Adaptive Generation with Probing

```python
# Pseudocode
accumulated_response = ""
probe_answers = []
adaptive_end = False

while not done and not adaptive_end:
    # Generate chunk of tokens
    chunk = generate(prompt, max_tokens=chunk_size)
    accumulated_response += chunk
    yield chunk

    # Send probe to extract current answer
    probe_response = generate(prompt + probe_suffix, max_tokens=20)
    answer = extract_answer(probe_response)
    probe_answers.append(answer)

    # Check certainty
    if len(probe_answers) >= threshold:
        recent_answers = probe_answers[-threshold:]
        if all_equal(recent_answers) and all_non_empty(recent_answers):
            if no_uncertain_words(recent_answers):
                adaptive_end = True
                yield final_answer(answer)
                break
```

### Algorithm 2: Mathematical Answer Equivalence

```python
def math_equal(pred, ref):
    # 1. String equality
    if pred.lower() == ref.lower():
        return True

    # 2. Numerical equality (with tolerance)
    if is_digit(pred) and is_digit(ref):
        return isclose(float(pred), float(ref), rel_tol=1e-4)

    # 3. Symbolic equality (SymPy)
    try:
        pred_expr = parse_latex(pred)
        ref_expr = parse_latex(ref)
        return simplify(pred_expr - ref_expr) == 0
    except:
        pass

    return False
```

---

## Installation & Setup

### Requirements
```toml
dependencies = [
    "openai",
    "rich",
    "prompt_toolkit",
    "pydantic",
    "datasets",
    "tqdm",
    "transformers",
    "latex2sympy2",
    "word2number",
]
```

### Installation
```bash
git clone https://github.com/hao-ai-lab/Dynasor.git
cd Dynasor
pip install .
```

### CLI Commands Registered
- `dynasor-vllm` / `dynasor` - vLLM native server
- `dynasor-openai` - OpenAI-compatible proxy
- `dynasor-chat` - Interactive chat
- `dynasor-sglang` - SGLang server

---

## Usage Examples

### 1. CLI Chat Interface
```bash
# Start vLLM server
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B -tp 1 --enable-prefix-caching

# Start Dynasor chat
dynasor-chat --base-url http://localhost:8000/v1 --dynasor-saving-effort mid
```

### 2. OpenAI-Compatible Server
```bash
# Start vLLM backend
vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-7B -tp 1 --enable-prefix-caching

# Start Dynasor proxy
dynasor-openai --base-url http://localhost:8000/v1 --port 8001

# Use with client
python examples/client.py --prompt "Solve x^2 + 4x = 4"
```

### 3. vLLM Native Server
```bash
# Single command - no separate vLLM server needed
dynasor-vllm --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --enable-prefix-caching

# Use with client
python examples/client-vllm.py
```

---

## Configuration

### Effort Levels
Controls optimization aggressiveness:

| Level  | Threshold | Chunk Size | Description |
|--------|-----------|------------|-------------|
| mild   | 8         | 64         | Minimal optimization, highest quality |
| low    | 5         | 64         | Light optimization |
| mid    | 3         | 64         | **Default** - balanced |
| high   | 2         | 64         | Aggressive optimization |
| crazy  | 2         | 32         | Maximum optimization, frequent probing |

**Threshold**: Number of consistent answers needed before early exit
**Chunk Size**: Tokens generated between probes

### Probe Configuration
Default probe suffix (can be customized):
```
"... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{"
```

### Uncertain Words
Words that indicate uncertainty (prevent early exit):
```python
uncertain_words = ["wait", "hold", "but", "okay", "no", "hmm"]
```

---

## Benchmarking

### Token Deprivation Experiments
Located in `benchmark/TokenDeprivation/`

**Run Benchmarks:**
```bash
# Edit run.sh to configure parameters
bash benchmark/TokenDeprivation/run.sh

# Visualize results
jupyter notebook benchmark/TokenDeprivation/post_process.ipynb
```

**Datasets:**
- AIME24 (American Invitational Mathematics Examination)
- AMC23 (American Mathematics Competitions)
- MATH500 (MATH dataset subset)

**Metrics:**
- Token savings percentage
- Accuracy maintenance
- Answer consistency

---

## Integration Points

### vLLM Integration
Dynasor extends vLLM's OpenAI server:
- Uses vLLM's `AsyncLLMEngine` for generation
- Extends `OpenAIServingCompletion` and `OpenAIServingChat`
- Maintains compatibility with vLLM features:
  - Prefix caching (recommended for probing)
  - LoRA adapters
  - Multi-GPU tensor parallelism
  - All vLLM sampling parameters

### SGLang Integration
Alternative inference backend:
- `sglang_adapter.py`: Adapts SGLang to Dynasor interface
- `sglang_server.py`: SGLang server wrapper
- Same adaptive compute logic

### OpenAI API Compatibility
Supports standard OpenAI API parameters:
- `temperature`, `top_p`, `max_tokens`
- `stream` for streaming responses
- `messages` format for chat
- `prompt` format for completions

Plus custom `adaptive_compute` parameter for Dynasor features.

---

## Code Flow

### Request Flow (vLLM Server)
```
Client Request
    ↓
FastAPI Router (/v1/completions or /v1/chat/completions)
    ↓
Detect adaptive_compute parameter
    ↓
handle_adaptive_compute() → [if adaptive_compute present]
    ↓
Loop:
    ├─→ Generate chunk (token_interval tokens)
    ├─→ Yield chunk to client
    ├─→ Send probe query
    ├─→ Extract answer from probe
    ├─→ Check certainty (consistency + no uncertain words)
    ├─→ If certain: yield final answer and break
    └─→ Continue if uncertain
```

### Probe-Answer-Check Cycle
```
1. Generate N tokens of reasoning
2. Append probe suffix to current text
3. Generate continuation (probe response)
4. Extract answer from probe response
5. Store answer in history
6. Check last K answers for consistency
7. If consistent → early exit
   Else → continue generation
```

---

## Extension Points

### Adding New Probes
Modify `probe_text` parameter:
```python
custom_probe = "Based on the above reasoning, the answer is: "
dynasor_openai --probe "$custom_probe"
```

### Custom Certainty Logic
Extend `should_early_exit()` in `dynasor/core/entropy.py`:
```python
def should_early_exit(answers, probe_text, uncertain_words,
                      threshold, is_certains):
    # Add custom logic here
    # Could incorporate:
    # - Confidence scores
    # - Perplexity metrics
    # - External verifiers
    pass
```

### New Dataset Support
Add to `dynasor/utils.py`:
```python
def load_dataset(dataset_name):
    if dataset_name == "your_dataset":
        data = load_jsonl(f"./data/{dataset_name}/test.jsonl")
        return data
```

### Custom Answer Extractors
Extend `extract_answer()` in `dynasor/core/evaluator.py` for domain-specific formats.

---

## Performance Considerations

### Why Prefix Caching is Important
Probing generates the same prefix multiple times:
```
Iteration 1: "User: Q\nAssistant: [reasoning1]" + probe
Iteration 2: "User: Q\nAssistant: [reasoning1][reasoning2]" + probe
Iteration 3: "User: Q\nAssistant: [reasoning1][reasoning2][reasoning3]" + probe
```

Without prefix caching, each probe recomputes the entire prefix.
With prefix caching: only the new tokens + probe are computed.

**Enable prefix caching:**
```bash
vllm serve MODEL --enable-prefix-caching
dynasor-vllm --model MODEL --enable-prefix-caching
```

### Optimization Trade-offs

**Aggressive Settings (high/crazy):**
- ✅ Maximum token savings
- ⚠️ May exit too early on complex problems
- ⚠️ More probe overhead

**Conservative Settings (mild/low):**
- ✅ Higher accuracy on difficult problems
- ⚠️ Less token savings
- ✅ Less probe overhead

---

## Debugging & Development

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Inspect Probe Responses
In `cot.py`, uncomment debug prints:
```python
# Line 126-128
print("=" * 100)
print(probe_text, answer, certain_count)
print("=" * 100)
```

### Monitor Early Exits
Check logs for:
```
Early exit on: {answer = } ({is_certains = })
```

### Test Mathematical Equivalence
```python
from dynasor.core.evaluator import math_equal

assert math_equal("2", "2.0")
assert math_equal("\\frac{1}{2}", "0.5")
assert math_equal("[1,2,3]", "(1,2,3)")
```

---

## Known Limitations

1. **Model-Specific**: Optimized for reasoning models (DeepSeek-R1 family)
   - May not work well with non-reasoning models
   - Probe format may need adjustment for other model families

2. **Math-Focused**: Current implementation optimized for mathematical reasoning
   - Answer extraction assumes mathematical notation
   - Uncertain words list may need expansion for other domains

3. **Streaming Only**: Adaptive compute requires streaming mode
   - Non-streaming requests bypass optimization

4. **Probe Overhead**: Each probe adds latency
   - Mitigated by prefix caching
   - Balance between probing frequency and savings

---

## Research Context

### Self-Doubt Phenomenon
Reasoning models exhibit a pattern where they:
1. Reach correct answer early (e.g., token 340)
2. Continue generating verification steps (up to token 1,340)
3. Waste 1,000 tokens second-guessing

**Example from paper:**
- Traditional model: 180 tokens → correct answer
- Reasoning model: 1,340 tokens → same answer (1,000 wasted)
- Dynasor: 340 tokens → correct answer (5.7× speedup)

### Certaindex Beyond CoT
The certainty metric generalizes to other algorithms:
- **Self-Consistency**: Select answer with highest certainty
- **MCTS**: Prune low-certainty branches
- **Beam Search**: Allocate compute to uncertain candidates

---

## Related Projects

### Integrations
- **NVIDIA TensorRT-LLM** (April 2025): [GitHub](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/scaffolding/contrib/Dynasor)
- **Snowflake Arctic Inference** (May 2025): [GitHub](https://github.com/snowflakedb/ArcticInference/tree/main/projects/dynasor)

### Dependencies
- **vLLM**: High-throughput LLM serving
- **OpenAI Python SDK**: API compatibility
- **SymPy**: Symbolic mathematics
- **latex2sympy2**: LaTeX parsing

---

## Citation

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

## Frequently Asked Questions

### Q: Does Dynasor require model fine-tuning?
**A:** No, it's completely training-free and works with pre-trained models.

### Q: What models are supported?
**A:** Any reasoning model that generates step-by-step solutions. Optimized for DeepSeek-R1 family but adaptable to others.

### Q: Does it hurt accuracy?
**A:** No, it maintains baseline accuracy by only exiting when highly certain.

### Q: What about non-math tasks?
**A:** The core algorithm works for any reasoning task. You may need to adjust:
- Probe format
- Answer extraction logic
- Uncertain words list

### Q: How much does probing cost?
**A:** With prefix caching: minimal (~20 extra tokens per probe)
Without prefix caching: significant (full context recomputation)

### Q: Can I disable Dynasor per-request?
**A:** Yes, omit the `adaptive_compute` parameter in requests.

---

## Contributing

This is a research project. Contributions welcome:
1. New probe strategies
2. Domain-specific adaptations
3. Additional inference backend integrations
4. Performance optimizations

---

## License

MIT License - See LICENSE file

---

## Support

- GitHub Issues: [hao-ai-lab/Dynasor](https://github.com/hao-ai-lab/Dynasor/issues)
- Research Group: HAO AI Lab
- Twitter/X: [@haoailab](https://x.com/haoailab)

---

*Last Updated: 2025-12-09*
*Generated by Claude Code*
