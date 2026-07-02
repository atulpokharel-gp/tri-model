# aimodel — pushing small LLMs to their limit on a 6 GB GPU

A hands-on lab exploring how far you can take small language models on **one NVIDIA
RTX 2060 (6 GB, Turing), Windows 11, Python 3.11**. Three connected arcs, each with
honest measurements — including the techniques that *backfired*.

Base model throughout: **Qwen2.5-1.5B-Instruct**, distilled to a **0.5B** student.

---

## The three arcs

### 1. Compression & inference — *make it small and fast*
Distillation, quantization, and engine choice, benchmarked head-to-head.
→ **[comparison.md](comparison.md)**

- 1.5B → 0.5B distillation, GGUF/llama.cpp, 4-bit NF4: **7.9× smaller, ~6× less VRAM, ~7× faster**.
- Honest losers: speculative decoding (0.87×), flash-attn on Turing/Vulkan (0.67×),
  self-improvement loop (collapsed 43%→0%).
- Free accuracy that *did* work: self-consistency@5 (0.5B: 50→88%).
- **Lesson:** fundamentals (fewer params, better engine) beat advanced tricks on small
  models + old GPUs.

Files: `infer.py`, `distill.py`, `quantize_student.py`, `self_improve.py`,
`explore_weights.py`, `bench_*.ps1`.

### 2. Long context — *make it hold more*
Extend the 1.5B's 32K context toward 128K and fit it on 6 GB.
→ **[LONG_CONTEXT_README.md](LONG_CONTEXT_README.md)**

- YaRN RoPE scaling + 4-bit weights + **8-bit KV cache** + chunked prefill + three
  **Turing-specific kernel fixes** (fp16-not-bf16, disable GQA-in-SDPA, `logits_to_keep=1`).
- Result: **~4K → reliable 64K** usable context (16×), verified by needle-in-a-haystack.
- Honest ceiling: 128K is blocked by **Windows lacking `expandable_segments`**, not the
  code — an OS/GPU change away, tested across 5 cache strategies.

Files: `load_qwen.py`, `smoke_test.py`.

### 3. Omni model — *make it see, hear, and speak*
Turn the 0.5B student into a single any-to-any multimodal model.
→ **[OMNI_PLAN.md](OMNI_PLAN.md)** (design + staged roadmap)

One frozen backbone + small trained projectors + one inference loop:

| Capability | Wire | Status |
|-----------|------|--------|
| READ  | text → text | ✅ |
| SPEAK | text → voice (EnCodec tokens) | ✅ |
| LISTEN | voice → text (Whisper → projector) | ✅ M2 |
| SEE | image → text (SigLIP → projector) | ✅ M3 |
| FUSE | image+text → answer, image-dependent | ✅ M4 "visual thinking" |
| OMNI | all of the above, one loop | ✅ M5 `omni_infer.py` |

- **Method:** freeze encoders + backbone, train only a ~2 M-param projector per modality
  (all under 2 GB VRAM). Proves a transformer is a *sequence-of-vectors* engine — project
  any modality into the shared 896-d space and one brain reasons across them.
- **Honest limits:** reasoning quality is bounded by the 0.5B (it echoes); ears/eyes are
  overfit to specific examples. All *data/scale* limits, not architecture — the pipeline
  is general.

Files: `audio_codec.py`, `extend_vocab.py`, `audio_in_encoder.py`, `vision_encoder.py`,
`projectors.py`, `train_tts*.py`, `train_m2_listen.py`, `train_m3_see.py`,
`train_m4_fuse.py`, `eval_m4.py`, `omni_infer.py`, `tts_infer.py`, `tts_data.py`,
`make_corpus.py`.

---

## How the arcs connect

They are not separate — they compound:

- **Compression** produced the 0.5B student that the **omni** model is built on.
- The **omni** model creates *long* fused sequences (an image ≈ 196 tokens, audio ≈
  hundreds), which is exactly what the **long-context** work keeps in 6 GB.
- The **Turing/Windows** wall (no CUDA flash-attn, no `expandable_segments`, the TDR
  watchdog) is the recurring antagonist across all three — and the fixes/patterns
  (kernel patches, resumable checkpointing) carry between them.

One thread: *small model + old GPU, pushed with fundamentals and honest measurement.*

---

## Quick start

```powershell
# text chat (0.5B, ~0.5 GB VRAM, ~106 tok/s via llama.cpp)
llama\bin\llama-cli.exe -m distilled-student.Q4_K_M.gguf -ngl 99 -cnv

# long-context (Python)
python -c "from load_qwen import load, chunked_generate; ..."   # see LONG_CONTEXT_README.md

# omni: voice/image/text -> text through one loop
python omni_infer.py
```

## Hardware / environment
RTX 2060 6 GB · Windows 11 · Python 3.11 · torch 2.7 (CUDA 11.8) · transformers 5.12 ·
bitsandbytes, hqq, EnCodec, Whisper, SigLIP. Models cached under `models/` (HF_HOME).
Vendored `llama.cpp` (build b9859) under `llama/`.

## Biggest untapped win
Update the NVIDIA driver → CUDA build of llama.cpp (Vulkan is the bottleneck), and/or run
under **Linux/WSL2** to unlock `expandable_segments` for true 128K context.
