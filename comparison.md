# Local Model Compression & Inference — Results

Hardware: NVIDIA RTX 2060 (6 GB VRAM), driver 517 / CUDA 11.7, Windows 11, Python 3.11.
Base model: `Qwen2.5-1.5B-Instruct` (teacher) → distilled to `Qwen2.5-0.5B` student.

## Master comparison — size, memory, speed

| # | Model | Params | Engine | Precision | Disk | VRAM | Gen speed |
|---|-------|--------|--------|-----------|------|------|-----------|
| 1 | Teacher (original download) | 1.54 B | PyTorch  | bf16    | 2944 MB | 3.09 GB | ~15 tok/s  |
| 2 | Teacher → GGUF              | 1.54 B | llama.cpp| Q4_K_M  |  986 MB | ~1.2 GB | 122.7 tok/s|
| 3 | Distilled student          | 0.49 B | PyTorch  | bf16    |  988 MB | 1.01 GB | 21.6 tok/s |
| 4 | Distilled student          | 0.49 B | PyTorch  | 4-bit NF4|  457 MB | 0.67 GB | 11.3 tok/s |
| 5 | Distilled student → GGUF   | 0.49 B | llama.cpp| f16     |  942 MB | ~1.0 GB | 148.5 tok/s|
| 6 | Distilled student → GGUF   | 0.49 B | llama.cpp| Q4_K_M  |  374 MB | ~0.5 GB | 106.2 tok/s|

From #1 → #6: **7.9x smaller on disk, ~6x less VRAM, ~7x faster.**

## What each technique actually did

| Technique | Effect measured | Verdict |
|-----------|-----------------|---------|
| Distillation (1.5B→0.5B)          | 3x smaller, faster, small quality drop | Won |
| Framework (PyTorch → llama.cpp)   | 21.6 → 148 tok/s, same model           | Biggest win (~7x) |
| GGUF Q4_K_M quantization          | 942→374 MB, gen 148→106 tok/s          | Memory win, slight speed cost |
| bitsandbytes 4-bit                | 988→457 MB, gen 21.6→11.3 tok/s        | Memory-only, slower |
| Speculative decoding (draft 10)   | 122.7 → 106.2 tok/s                     | 0.87x — SLOWER |
| Self-improvement loop (STaR)      | 43.3% → 0% accuracy                     | Collapsed |

## Quality (2-digit x 2-digit multiplication accuracy)

| Model | Accuracy |
|-------|----------|
| Distilled student (baseline)   | 43.3% |
| After "self-improvement" loop  | 0.0% (catastrophic forgetting / collapse) |

## Key lessons

1. **Fundamentals won; advanced tricks lost** — on a 0.5B–1.5B model on a fast GPU,
   the winners were fewer parameters (distillation) and a better engine (llama.cpp).
2. **Advanced techniques need large, memory-bound models.** Speculative decoding,
   quantization-for-speed, and self-improvement are built for 7B+ models. At 0.5B
   on an RTX 2060, their overhead outweighs their benefit.
3. **Speculative decoding never changes output quality** — it reproduces the target
   model's output exactly, only (ideally) faster. Speed and intelligence are separate axes.
4. **Self-improvement is real but fragile** — it needs a bootstrappable task, lots of
   verified data, gentle fine-tuning, and mixing in general data to avoid forgetting.

## Deployable artifact

`distilled-student.Q4_K_M.gguf` — 374 MB, ~0.5 GB VRAM, ~106 tok/s.

```powershell
# chat
A:\aimodel\llama\bin\llama-cli.exe -m A:\aimodel\distilled-student.Q4_K_M.gguf -ngl 99 -cnv
# OpenAI-compatible API server
A:\aimodel\llama\bin\llama-server.exe -m A:\aimodel\distilled-student.Q4_K_M.gguf -ngl 99
```

## Speed vs. accuracy head-to-head (Q4_K_M, 8-question quiz, same GPU)

| Model         | Accuracy | Speed        | VRAM    | Best for              |
|---------------|----------|--------------|---------|-----------------------|
| 0.5B distilled| 75%      | 178.6 tok/s  | ~0.5 GB | max speed             |
| 3B            | 88%      | 106.8 tok/s  | ~2.3 GB | balanced sweet spot   |
| 7B            | 100%     | 63.0 tok/s   | ~5 GB   | max accuracy          |

Clean, monotonic: bigger = more accurate, slower. This is the most reliable lever
for both — and unlike the advanced tricks below, it actually works on this hardware.

## Advanced optimizations tested on RTX 2060 + Vulkan (all backfired)

| Optimization             | Result   | Why it failed here |
|--------------------------|----------|--------------------|
| Speculative decoding 1.5B| 0.87x    | tiny model, no spare GPU parallelism |
| Speculative decoding 7B  | 0.98x    | RTX 2060 saturated even at batch=1; needs datacenter GPU |
| Flash-attention + KV q8  | 0.67x    | Turing has no FA/tensor-core path on Vulkan |

Untapped win: update NVIDIA driver -> use a CUDA build of llama.cpp (Vulkan is the bottleneck).

## Self-consistency (free accuracy, no training) — sample 5, majority-vote

| Model          | Greedy (1x) | Self-consistency@5 | Gain     |
|----------------|-------------|--------------------|----------|
| 0.5B distilled | 50%         | 88%                | +38 pts  |
| 3B             | 88%         | 100%               | +12 pts  |

Key result: 0.5B@SC5 (88%) == 3B greedy; 3B@SC5 (100%) == 7B greedy at <half the VRAM.
It trades ~5x compute-time for accuracy -> ideal when VRAM-constrained (this card).

## Recommendation

- Default: 3B Q4_K_M (88% @ ~107 tok/s, leaves ~3.5 GB free).
- 7B-level accuracy on the 3B: add self-consistency@5 (100%), still only ~2.3 GB VRAM.
- Accuracy-critical: 7B Q4_K_M (100% @ ~63 tok/s).
- High-throughput/simple: 0.5B distilled (75% @ ~179 tok/s).
- Free accuracy: chain-of-thought, self-consistency, tools/RAG (no runtime cost).
