# tri-model — pushing small LLMs to their limit on a 6 GB GPU

A hands-on lab exploring how far a small language model can go on **one NVIDIA RTX 2060
(6 GB, Turing), Windows 11, Python 3.11** — with honest measurements, including the
techniques that *backfired*.

Base model throughout: **Qwen2.5-1.5B-Instruct**, distilled to a **0.5B** student, then
grown into a single any-to-any multimodal ("omni") model.

> **One thread:** *small model + old GPU, pushed with fundamentals and honest measurement.*

---

## Table of contents
- [The three arcs](#the-three-arcs)
- [How the arcs connect](#how-the-arcs-connect)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Hardware / environment](#hardware--environment)
- [What's next](#whats-next)
- [License](#license)

---

## The three arcs

### 1. Compression & inference — *make it small and fast*
Distillation, quantization, and engine choice, benchmarked head-to-head.
→ **[comparison.md](comparison.md)**

- 1.5B → 0.5B distillation + GGUF/llama.cpp + 4-bit NF4: **7.9× smaller, ~6× less VRAM, ~7× faster**.
- Honest losers: speculative decoding (0.87×), flash-attn on Turing/Vulkan (0.67×),
  self-improvement loop (collapsed 43% → 0%).
- Free accuracy that *did* work: self-consistency@5 (0.5B: 50 → 88%).
- **Lesson:** fundamentals (fewer params, better engine) beat advanced tricks on small
  models + old GPUs.

### 2. Long context — *make it hold more*
Extend the 1.5B's 32K context toward 128K and fit it on 6 GB.
→ **[LONG_CONTEXT_README.md](LONG_CONTEXT_README.md)**

- YaRN RoPE scaling + 4-bit weights + **8-bit KV cache** + chunked prefill + three
  **Turing-specific kernel fixes** (fp16-not-bf16, disable GQA-in-SDPA, `logits_to_keep=1`).
- Result: **~4K → reliable 64K** usable context (16×), verified by needle-in-a-haystack.
- Honest ceiling: 128K is blocked by **Windows lacking `expandable_segments`**, not the
  code — an OS/GPU change away, tested across 5 cache strategies.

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

---

## How the arcs connect

They are not separate — they compound:

- **Compression** produced the 0.5B student the **omni** model is built on.
- The **omni** model creates *long* fused sequences (an image ≈ 196 tokens, audio ≈
  hundreds), which is exactly what the **long-context** work keeps in 6 GB.
- The **Turing/Windows** wall (no CUDA flash-attn, no `expandable_segments`, the TDR
  watchdog) is the recurring antagonist across all three — and the fixes (kernel patches,
  resumable checkpointing) carry between them.

---

## Quick start

> **Note:** model weights (`*.gguf`, `*.pt`) and datasets are **not** in this repo — they
> exceed GitHub's size limits. Regenerate them with the scripts below, or wire up
> [Git LFS](https://git-lfs.com/) / a HuggingFace model repo. See
> [Repository layout](#repository-layout).

```powershell
# 1. text chat (0.5B, ~0.5 GB VRAM, ~106 tok/s via llama.cpp)
llama\bin\llama-cli.exe -m distilled-student.Q4_K_M.gguf -ngl 99 -cnv

# 2. long-context (Python) — see LONG_CONTEXT_README.md for the full call
python -c "from load_qwen import load, chunked_generate; ..."

# 3. omni: voice / image / text -> text through one loop
python omni_infer.py
```

Rebuild the artifacts from scratch:

```powershell
python distill.py            # 1.5B teacher -> 0.5B student
python quantize_student.py   # -> 4-bit NF4 / GGUF
python make_corpus.py        # SAPI speech corpus (+ free transcripts)
python train_m2_listen.py    # train the LISTEN projector
python train_m3_see.py       # train the SEE projector
python train_m4_fuse.py      # train the FUSE / visual-thinking projector
```

---

## Repository layout

| Area | Key files |
|------|-----------|
| **Compression** | `distill.py`, `quantize_student.py`, `self_improve.py`, `explore_weights.py`, `infer.py`, `bench_*.ps1` |
| **Long context** | `load_qwen.py`, `smoke_test.py` |
| **Omni — encoders/codecs** | `audio_codec.py`, `image_codec.py`, `audio_in_encoder.py`, `vision_encoder.py`, `extend_vocab.py`, `projectors.py` |
| **Omni — training** | `train_tts*.py`, `train_m2_listen.py`, `train_m3_see.py`, `train_m4_fuse.py`, `img_data.py`, `tts_data.py`, `make_corpus.py`, `make_images.py` |
| **Omni — inference/eval** | `omni_infer.py`, `tts_infer*.py`, `infer_img.py`, `eval_m4.py`, `gsm8k.ps1` |
| **Docs** | `README.md`, `comparison.md`, `LONG_CONTEXT_README.md`, `OMNI_PLAN.md`, `CLAUDE.md` |

Ignored (regenerate locally): `*.gguf`, `*.pt`, `models/`, `*-student*/`, `llama/`,
`corpus*/`, `img_corpus/`, `samples/`. See [.gitignore](.gitignore).

---

## Hardware / environment
RTX 2060 6 GB · Windows 11 · Python 3.11 · torch 2.7 (CUDA 11.8) · transformers 5.12 ·
bitsandbytes · hqq · EnCodec · Whisper · SigLIP. Models cached under `models/` (HF_HOME).
Vendored `llama.cpp` (build b9859) under `llama/`.

---

## What's next

Concrete, prioritized directions — roughly in order of effort-to-payoff.

### 🔓 Unblock the platform (biggest untapped win)
- [ ] **Update the NVIDIA driver → CUDA build of llama.cpp.** Vulkan is the current
      inference bottleneck; a CUDA build should recover the flash-attn and speculative
      losses seen on Turing.
- [ ] **Run under Linux / WSL2** to unlock `expandable_segments` — the single change that
      moves long context from a reliable **64K → the full 128K** target.

### 🧠 Push the omni model past "echoing"
- [ ] **M6 — visual chain-of-thought:** reason *through* vision tokens on synthetic
      reasoning-over-image data; target a measurable grounding gain (see OMNI_PLAN §4).
- [ ] **Scale the projectors beyond overfit:** move ears/eyes from single-example overfit
      to a small corpus (SAPI ASR pairs, a COCO subset) so LISTEN/SEE generalize.
- [ ] **LoRA joint fine-tune** (rank 8–16) on interleaved multimodal sequences with
      **text-only replay** to prevent language forgetting (OMNI_PLAN §5).
- [ ] **Swap the backbone to the 1.5B** to lift the reasoning ceiling — projector dims
      just change 896 → 1536; the pipeline is unchanged.

### 📦 Reproducibility & packaging
- [ ] Add a `requirements.txt` / `environment.yml` pinning the exact stack.
- [ ] Wire model weights to **Git LFS** or a **HuggingFace repo** so artifacts are
      versioned without bloating git.
- [ ] Add a `download_models.py` / `Makefile` so a fresh clone can fetch weights and run
      `omni_infer.py` in one command.
- [ ] CI smoke test (`smoke_test.py`) that runs on every push.

### 📊 Measurement
- [ ] Broaden eval beyond GSM8K/needle-in-a-haystack (e.g. MMLU subset, a small VQA set).
- [ ] Publish a single benchmark table aggregating `bench_*` + `*_results.txt`.

Contributions and issues welcome.

---

## License

Released under the **MIT License** — see [LICENSE](LICENSE).
