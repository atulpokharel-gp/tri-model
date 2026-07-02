# Qwen2.5-1.5B-Instruct — long context on a 6 GB GPU

Extends the model's usable context far past its 32K training length and runs it on a
6.4 GB RTX 2060 (Turing). Two techniques, plus three hardware-specific fixes that were
required to make them actually work on this GPU.

## Results (RTX 2060, 6.4 GB)

| Setup | Usable context | Retrieval | Notes |
|-------|----------------|-----------|-------|
| Baseline: fp16 weights + fp16 KV | **~4K** | ✅ | OOM at 8K |
| 4-bit weights + 8-bit KV + kernel fix | **~48K** | ✅ | `smoke_test.py` |
| + chunked prefill (`chunked_generate`) | **64K** (3.43 GB) | ✅ | verified twice |
| 96K+ | ✗ | — | native crash on Windows (see ceiling below) |

Needle-in-a-haystack retrieval is correct at every step up to 64K (a passphrase hidden
~10% into the prompt is recalled verbatim). **16× the fp16 baseline.**

## The two techniques you asked for
1. **4-bit NF4 weights** (bitsandbytes): ~3 GB → ~1 GB, freeing VRAM for KV cache.
2. **Quantized KV cache** (HQQ, 8-bit): shrinks the cache and, crucially, **8-bit not
   4-bit** — on a 1.5B model with only 2 KV heads, 4-bit KV destroys retrieval quality
   for almost no memory saving. Measured, not assumed.

## Three Turing-specific fixes (all in `load_qwen.py`)
These are why a naive config edit silently OOMs on this GPU:
1. **fp16, never bf16.** Turing's memory-efficient attention kernel rejects bf16 and
   falls back to the math kernel, which materializes the full N×N score matrix (a
   multi-GB spike). `load()` forces fp16 activations.
2. **No GQA-in-SDPA.** transformers passes `enable_gqa=True` whenever the mask is None;
   Turing's efficient kernel can't do grouped-query attention → "no available kernel" →
   math fallback → OOM. `_patch_gqa_for_pre_ampere()` forces `repeat_kv` instead. This
   single fix moved the ceiling from 8K to 32K+. (Auto-gated to compute capability < 8.0,
   so it's a no-op on Ampere and newer.)
3. **`logits_to_keep=1` during prefill.** The `[chunk × 152K-vocab]` logits tensor is
   ~1.2 GB per chunk and unneeded mid-prefill. Skipping it is what makes 64K+ fit.

## Context extension
YaRN RoPE scaling (`factor=4.0` → 131072 positions), injected at load time so the shared
model cache stays pristine 32K and everyday short-prompt use isn't degraded by static
YaRN. This is Qwen's officially supported method; 128K is the validated ceiling for the
1.5B model — beyond that, quality falls off regardless of hardware.

## Usage
```python
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # for the longest prompts
from load_qwen import load, chunked_generate

model, tok = load(long_context=True, quant_4bit=True)

# Short/medium prompts (< ~48K): normal generate works
ids = tok(text, return_tensors="pt").input_ids.to("cuda")
out = chunked_generate(model, ids, max_new_tokens=256)   # also fine for any length
print(tok.decode(out[0], skip_special_tokens=True))
```
For everyday (non-long) use, `load()` with no args gives the pristine 32K model, fastest
and highest quality.

## Files
- `load_qwen.py` — loader (`load`), quantized KV (`make_quant_kv`), long-context
  generation (`chunked_generate`), and the Turing fixes.
- `smoke_test.py` — needle-in-haystack benchmark. `python smoke_test.py [--fp16] [lengths...]`
- `verify_128k.py` — 96K/128K verification.

## Dependencies added
- `hqq` (8-bit KV cache backend). bitsandbytes was already present.

## The honest ceiling
The config allows 128K; **hardware + OS are the limit**, not the model config.

- **64K works reliably** at 3.43 GB (verified twice). Peak memory has headroom, so the
  wall is not steady-state capacity.
- **>64K is unstable** on this machine — usually a *native* CUDA fault (process death,
  not a catchable Python OOM), occasionally a clean OOM ~500 MB short at 128K.

Root cause: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — the allocator feature
that defragments VRAM for exactly this large-cache workload — **is not supported on
Windows**. Without it, running the 6 GB card at its limit fragments until the context
faults. Five cache strategies were tested to work around it; all hit the same wall >64K:

| Strategy | >64K result |
|----------|-------------|
| Dynamic 8-bit quantized KV | native crash (fragmentation) |
| CPU-offloaded dynamic KV | crash + quality regression |
| Full-size static fp16 KV | clean OOM (~500 MB short at 128K) |
| Offloaded static KV | native crash (even at 64K) |
| Right-sized static fp16 KV | native crash |

To reach 96K–128K from here you need one of:
1. **Linux** (enables `expandable_segments`) on the same GPU — most likely unblocks 128K.
2. A **bigger GPU** (≥12 GB) — fast, true 128K with normal `generate()`.

Bottom line: on **Windows + 6 GB Turing, 64K is the reliable, verified ceiling** — already
16× the fp16 baseline of ~4K. 128K is not a config change away; it's an OS or GPU change away.
