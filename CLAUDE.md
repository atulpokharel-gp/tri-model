# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-developer research lab pushing small LLMs to their limit on **one RTX 2060 (6 GB,
Turing/sm_75), Windows 11, Python 3.11**. Not a package — a collection of self-contained
experiment scripts sharing a base model (Qwen2.5-1.5B-Instruct, distilled to 0.5B). Three
connected arcs, each with its own doc:

- **`comparison.md`** — compression & inference benchmarks (distillation, GGUF, quant, what backfired)
- **`LONG_CONTEXT_README.md`** — extending 32K→64K context on 6 GB
- **`OMNI_PLAN.md`** — turning the 0.5B into a see/hear/speak multimodal model (staged M1–M6)
- **`README.md`** — how the three arcs connect

Read the relevant arc doc before working in that area.

## Environment gotchas (the recurring antagonist — read before running GPU code)

These are hardware/OS limits, not bugs. They cost hours if unknown:

- **fp16, never bf16.** Turing's memory-efficient SDPA kernel rejects bf16 and silently
  falls back to the math kernel (materializes the full N×N score matrix → OOM). Load models
  with `dtype=torch.float16`. `load_qwen.py` enforces this.
- **GQA-in-SDPA is unsupported on pre-Ampere.** transformers passes `enable_gqa=True` when
  the mask is None; the Turing efficient kernel aborts ("no available kernel") → math
  fallback → OOM. `load_qwen._patch_gqa_for_pre_ampere()` monkeypatches `use_gqa_in_sdpa`
  to force `repeat_kv` instead. Auto-gated to compute capability < 8.0.
- **`expandable_segments` does NOT exist on Windows.** This PyTorch allocator feature is why
  128K context is unreachable here; without it long prefills fragment VRAM until the CUDA
  context faults. This is the hard ceiling — an OS change (Linux/WSL2), not a code change.
- **Windows GPU TDR watchdog** resets the driver if a GPU op runs >~2 s. Long training loops
  crash with **no Python traceback** (native exit 127/1). Mitigation used repo-wide:
  frequent checkpoints + a resume-from-checkpoint retry loop, and small per-step GPU bursts
  (single-example SGD, not large accumulation). See `train_tts_corpus.py`, `train_m4_fuse.py`.
- **Desktop-app GPU contention.** Browsers/Teams/etc. can pin the card at 90–100% util,
  which *triggers* the TDR resets on otherwise-fine code. If runs suddenly start crashing,
  check `nvidia-smi` util before assuming a code bug. Do NOT kill processes you didn't start.
- **KV-cache quant:** 8-bit (HQQ), not 4-bit — 4-bit destroys retrieval on a 1.5B/0.5B
  model (only 2 KV heads) for near-zero memory saving.

## Conventions

- **Model cache is local:** every script sets `os.environ.setdefault("HF_HOME", r"A:\aimodel\models")`
  before importing transformers. Keep this — it keeps ~20 GB of weights inside the project.
- **Absolute Windows paths** (`r"A:\aimodel\..."`) are used throughout intentionally.
- **Output on Windows console:** wrap stdout with `PYTHONIOENCODING=utf-8` when a script may
  print model output (fullwidth chars crash cp1252). Filter/encode with `.encode("ascii","replace")`.
- Trained artifacts save to sibling dirs: `distilled-student/`, `tts-student/`, etc.;
  projectors save as `*.pt` at repo root.

## The omni architecture (the big idea — needs multiple files to grasp)

One **frozen** Qwen-0.5B backbone (`distilled-student/`, hidden dim **896**) is a
sequence-of-vectors reasoner. Each modality is projected into that shared 896-d space by a
small **trainable projector**; the encoders and backbone stay frozen, so training a new
modality *cannot corrupt* text ability and fits well under 2 GB.

```
audio → Whisper enc (❄, audio_in_encoder.py) → AudioInProjector (■) ─┐
image → SigLIP ViT  (❄, vision_encoder.py)    → VisionProjector  (■) ─┼→ Qwen-0.5B (❄) → text
text  → native embeddings ───────────────────────────────────────────┘   or → EnCodec tokens → voice
```

- `projectors.py` — the only new trainable weights (~2 M params each). ❄=frozen, ■=trained.
- Input modalities are spliced as **continuous embeddings** into `inputs_embeds` (not token
  ids); audio-OUT is **discrete tokens** the model generates (vocab extended by
  `extend_vocab.py`: EnCodec codes become "words", layout `AUDIO_BASE + cb*1024 + code`).
- Because the backbone is frozen, independently-trained projectors **compose** — one loop
  (`omni_infer.py`, `OmniModel`) handles any mix of modalities.
- Training pattern (mirror across modalities): freeze all, build a sequence
  `[prompt emb][modality vectors][sep emb][target text]`, mask loss to the target region,
  train the projector only. See `train_m2_listen.py` / `train_m3_see.py` / `train_m4_fuse.py`.
- **Current projectors are single-example overfits** (proof-of-wire, not general): ears know
  only `clip0`, eyes only the two shape images. The pipeline is general; coverage = data.

## Common commands

```bash
# --- text inference (PyTorch, 1.5B) ---
python infer.py "prompt"            # or --chat

# --- GGUF via vendored llama.cpp (fast path) ---
llama\bin\llama-cli.exe   -m distilled-student.Q4_K_M.gguf -ngl 99 -cnv
llama\bin\llama-server.exe -m distilled-student.Q4_K_M.gguf -ngl 99

# --- compression arc ---
python distill.py                   # 1.5B -> 0.5B logit distillation -> distilled-student/
python quantize_student.py          # 4-bit NF4 + size/speed bench
python self_improve.py              # STaR loop (known to collapse — see comparison.md)

# --- long-context arc ---
python smoke_test.py [--fp16] [lengths...]   # needle-in-haystack benchmark
# use load_qwen.load(long_context=True, quant_4bit=True) + chunked_generate()

# --- omni arc (run each; projector .pt is the artifact) ---
python audio_in_encoder.py          # smoke-test the frozen ears
python vision_encoder.py            # smoke-test the frozen eyes
python train_m2_listen.py           # overfit clip0 -> audio_in_projector.pt
python train_m3_see.py              # overfit img0  -> vision_projector.pt
python train_m4_fuse.py             # VQA fusion (resumable) -> vision_projector_vqa.pt
python eval_m4.py                   # eval M4 from checkpoint (separate short process)
python omni_infer.py                # unified voice/image/text -> text loop
python tts_infer.py "text" out.wav  # text -> model emits audio tokens -> wav

# --- benchmark harnesses (PowerShell, drive llama.cpp) ---
.\bench_spec.ps1  .\bench_sc.ps1  .\bench_quiz.ps1   # results -> *_results.txt
```

There is **no build/lint/test suite**; scripts are the unit of work and each has a
`__main__` self-test. "Verifying" means running the script and reading its printed
before/after or benchmark output.

## When training on this hardware

Prefer: `dtype=torch.float16`, 8-bit Adam (`bitsandbytes`), gradient checkpointing, batch
1–3, frequent checkpoints, and a resume loop around the script so a TDR reset continues
instead of restarting. Converge fast and stop — long runs invite the watchdog.
