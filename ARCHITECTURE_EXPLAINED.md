# Dynasor Architecture: What Server Are We Using?

## Yes - This Uses dynasor-vllm Native Server ✓

The setup uses **`dynasor-vllm`**, which is Dynasor's **native vLLM integration** with built-in adaptive compute.

---

## Three Server Options in Dynasor

Dynasor provides three ways to serve models:

### 1. `dynasor-vllm` (Native vLLM) ⭐ **WE USE THIS**
```bash
dynasor-vllm --model MODEL --enable-prefix-caching
```

**What it is:**
- Complete vLLM OpenAI-compatible server
- Built-in adaptive compute support
- No separate vLLM server needed
- Single command, everything included

**Location in code:**
- `dynasor/cli/vllm_server.py` - Main server
- `dynasor/cli/serving_completion.py` - Adaptive compute handler
- `dynasor/cli/serving_chat.py` - Chat handler

**How it works:**
1. Starts full vLLM inference engine
2. Adds `/v1/completions` and `/v1/chat/completions` endpoints
3. Detects `adaptive_compute` parameter in requests
4. Routes to `handle_adaptive_compute()` function
5. Implements probe-in-the-middle with early stopping

### 2. `dynasor-openai` (Proxy)
```bash
# Requires separate vLLM server running
vllm serve MODEL --port 8000
dynasor-openai --base-url http://localhost:8000/v1 --port 8001
```

**What it is:**
- Lightweight proxy wrapper
- Sits in front of existing vLLM server
- Adds adaptive compute on top

### 3. `dynasor-chat` (CLI)
```bash
# Requires separate vLLM server running
dynasor-chat --base-url http://localhost:8000/v1
```

**What it is:**
- Interactive command-line interface
- For manual testing/chatting
- Not for benchmarks

---

## What We're Running: dynasor-vllm Architecture

### In the SLURM Script

**Line 73-81:**
```bash
dynasor-vllm \
    --model "${MODEL}" \
    --host "${SERVER_HOST}" \
    --port "${SERVER_PORT}" \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 32768 \
    &
```

This starts the **native dynasor-vllm server** which:
1. ✓ Loads the model using vLLM engine
2. ✓ Starts FastAPI server on port 8000
3. ✓ Enables prefix caching (critical for probing!)
4. ✓ Provides OpenAI-compatible API endpoints
5. ✓ Has built-in adaptive compute logic

### In the Benchmark Script

**When we make requests:**
```python
response = client.completions.create(
    model=model,
    prompt=prompt,
    max_tokens=max_tokens,
    extra_body={
        "adaptive_compute": {
            "mode": "prompting",
            "probe_text": probe_text,
            "probe_text_end": probe_text_end,
            "certainty_window": 3,
            "token_interval": 64,
        }
    }
)
```

The server:
1. Detects `adaptive_compute` parameter
2. Routes to `handle_adaptive_compute()` in `vllm_server.py:407-511`
3. Implements the probe-check-exit loop
4. Returns early when certainty threshold met

---

## How Adaptive Compute Works in dynasor-vllm

### Request Flow

```
Client Request
    ↓
POST /v1/completions (with adaptive_compute parameter)
    ↓
vllm_server.py:create_completion() [line 513]
    ↓
Detects adaptive_compute [line 524]
    ↓
handle_adaptive_compute() [line 407]
    ↓
LOOP:
  ├─ Generate token_interval tokens (64 tokens)
  ├─ Yield tokens to client (streaming)
  ├─ Send probe query: prompt + probe_text
  ├─ Extract answer from probe response
  ├─ Store answer in history
  ├─ Check if last certainty_window answers (3) are consistent
  ├─ If consistent → EXIT with final answer
  └─ Else → Continue loop
```

### Code Reference

**vllm_server.py (lines 407-511):**
```python
async def handle_adaptive_compute(request: CompletionRequest, raw_request: Request):
    """Main adaptive compute handler"""

    # Setup
    certainty_window = adaptive_compute.get("certainty_window", 2)
    token_interval = adaptive_compute.get("token_interval", 32)

    # Loop: generate → probe → check
    while remaining_tokens > 0:
        # Generate chunk
        for output in generator:
            yield output

        # Send probe
        probe_response = await handler.create_completion(probe_request)
        answer = obtain_answer(probe_response)
        answers.append(answer)

        # Check for early exit
        if should_early_exit(answers, certainty_window):
            yield final_answer
            break
```

**serving_completion.py:**
```python
class AdaptiveComputeOpenAIServingCompletion(OpenAIServingCompletion):
    """Extended completion handler for adaptive compute"""

    async def create_completion(self, request, raw_request):
        # Handles the actual generation calls
        # Both main generation and probe queries
```

**entropy.py:**
```python
def should_early_exit(answers, probe_text, uncertain_words,
                      certainty_window, is_certains):
    """Determines if we should stop generating"""

    # Check 1: Enough answers collected?
    if len(answers) < certainty_window:
        return False

    # Check 2: No uncertain words in probe?
    if any(word in probe_text.lower() for word in uncertain_words):
        return False

    # Check 3: All answers consistent?
    if eqaul_group(answers[-certainty_window:]):
        return True
```

---

## Why This Approach?

### Advantages of dynasor-vllm

**Single Server:**
- No need to run separate vLLM + proxy
- Simpler deployment
- Better performance (no extra hop)

**Integrated Adaptive Compute:**
- Built into serving layer
- Direct access to vLLM engine
- Efficient probing with prefix caching

**Full vLLM Features:**
- Tensor parallelism
- Prefix caching
- All vLLM optimizations
- OpenAI API compatibility

---

## Verification

You can verify you're using the native dynasor-vllm server:

```bash
# 1. Check the command used
ps aux | grep dynasor-vllm
# Should show: dynasor-vllm --model ...

# 2. Check the endpoint
curl http://localhost:8000/v1/models
# Should return model list from dynasor-vllm server

# 3. Test adaptive compute
python test_dynasor_server.py
# Test 3 should pass: "Generation with adaptive compute"
```

---

## Comparison: dynasor-vllm vs dynasor-openai

### dynasor-vllm (What we use)
```
┌─────────────────────────────┐
│   dynasor-vllm Server       │
│                             │
│  ┌──────────────────────┐  │
│  │  vLLM Engine         │  │
│  │  - Model Loading     │  │
│  │  - Inference         │  │
│  │  - Prefix Caching    │  │
│  └──────────────────────┘  │
│            ↕                │
│  ┌──────────────────────┐  │
│  │  Adaptive Compute    │  │
│  │  - Probing           │  │
│  │  - Certainty Check   │  │
│  │  - Early Exit        │  │
│  └──────────────────────┘  │
│            ↕                │
│  ┌──────────────────────┐  │
│  │  OpenAI API          │  │
│  │  /v1/completions     │  │
│  │  /v1/chat/completions│  │
│  └──────────────────────┘  │
└─────────────────────────────┘
         ↕
    Client Request
```

**Advantages:**
- ✓ Single process
- ✓ Better performance
- ✓ Simpler deployment
- ✓ Direct access to engine

### dynasor-openai (Alternative)
```
┌─────────────────┐      ┌──────────────────┐
│  vLLM Server    │      │ dynasor-openai   │
│  (Port 8000)    │◄────►│ Proxy            │
│                 │      │ (Port 8001)      │
│  - Inference    │      │ - Adaptive Compute│
│  - Prefix Cache │      │ - Probing        │
└─────────────────┘      └──────────────────┘
                                  ↕
                            Client Request
```

**Advantages:**
- ✓ Can wrap existing vLLM server
- ✓ Useful if vLLM already running

**Disadvantages:**
- ✗ Two processes to manage
- ✗ Extra network hop
- ✗ More complex deployment

---

## Summary

**Question:** "Will this use the dynasor-vllm compatible server?"

**Answer:** **YES!** ✓

The setup uses:
- **Command:** `dynasor-vllm`
- **What it is:** Native vLLM server with built-in adaptive compute
- **Code location:** `dynasor/cli/vllm_server.py`
- **How it works:** Single integrated server handling both inference and adaptive compute
- **Our configuration:** certainty_window=3, token_interval=64

**Verification:**
```bash
# Check server is running
ps aux | grep dynasor-vllm

# Test adaptive compute works
python test_dynasor_server.py  # Test 3 should pass
```

---

*This is the recommended and most efficient way to use Dynasor!*
