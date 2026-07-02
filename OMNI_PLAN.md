# Qwen-Omni-Mini — a single model that listens, sees, thinks, reads, and speaks

Design doc + staged roadmap for turning the `distilled-student` (Qwen2.5-0.5B) into a
unified any-to-any multimodal model on a 6 GB RTX 2060.

> **Thesis.** A transformer is not a "language" model — it is a sequence-of-vectors
> reasoning engine. If every modality is projected into the *same* 896-dim embedding
> space, one backbone can perceive and reason across all of them. You already proved the
> pattern once (`extend_vocab.py` gave the model a mouth). This generalizes it.

---

## 1. Architecture

```
  LISTEN                                                         SPEAK
 mic → wav → [Whisper enc ❄] → [audio-in proj] ─┐      ┌→ [EnCodec tokens] → EnCodec dec → voice
                                                 │      │   (already built)
  SEE                                            ▼      │
 img → [SigLIP ViT ❄] → [vision proj] ──────→ Qwen2.5-0.5B ──┤
                                                 backbone     │
  READ                                           ▲   (896-d)  └→ [text head] → text
 text → [native embeddings] ────────────────────┘
                                                 │
                                   VISUAL THINKING = reasoning over the
                                   vision/audio vectors already in the
                                   sequence. No pixels generated.

 ❄ = frozen pretrained encoder   ■ = small trainable projector (what we actually train)
```

Three component types:

| Type | Component | Trainable? | Role |
|------|-----------|-----------|------|
| Perception | Whisper-base encoder (audio-in) | ❄ frozen | wav → 512-d frame embeddings |
| Perception | SigLIP-base ViT (vision-in) | ❄ frozen | image → 768-d patch embeddings |
| **Adapter** | **audio-in projector** (512→896 MLP + downsample) | ✅ **train** | align sound into backbone space |
| **Adapter** | **vision projector** (768→896 MLP) | ✅ **train** | align pixels into backbone space |
| Reasoning | Qwen2.5-0.5B (`distilled-student`) | ❄ / LoRA | the one brain |
| Output | text head (native, tied) | ✅ (via LoRA) | reply as text |
| Output | EnCodec audio tokens (in vocab) | ✅ done | reply as voice |

**Why freeze the encoders + backbone and train only projectors:** it's cheap (a few M
params), fits 6 GB trivially, and — critically — it **can't corrupt the model's text
ability** (the failure mode that collapsed the self-improvement run). Joint fine-tuning
comes later, via LoRA, once each wire is proven.

---

## 2. Concrete component choices

- **Backbone:** `distilled-student` — hidden 896, 24 layers, vocab 151936, ctx 32K.
  (Swap to the 1.5B for more capability later; projector dims just change to 1536.)
- **Audio-in encoder:** `openai/whisper-base` encoder — ~20 M params, 512-d, 1500 frames
  per 30 s. Pool ×4 (stride conv in the projector) → ~375 tokens / 30 s.
- **Vision encoder:** `google/siglip-base-patch16-224` — ~200 M params, 768-d, 196 patches
  per image. (CLIP ViT-B/32 is a lighter fallback.)
- **Audio-out:** existing `audio_codec.py` (EnCodec 24 kHz, 2 codebooks, ~150 tok/s),
  vocab already extended by `extend_vocab.py`.

**Projector spec** (per modality): `Linear(enc_d → 896) → GELU → Linear(896 → 896)`, plus
a strided downsample for audio. ~1–2 M params each. This is the *only* new thing to train
per modality.

---

## 3. The 6 GB trick: precompute + cache encoder outputs

Frozen encoders never need gradients, so **run them once, offline, and cache the
embeddings to disk.** Then training touches only the tiny projectors over cached vectors —
the ViT/Whisper/backbone don't even have to be resident during projector training.

```
stage 0 (offline):  images/audio → encoders → *.pt embedding cache
stage 1 (train):    cached embeddings → projector → backbone(frozen) → CE loss
```

This is what makes multimodal training feasible on this card at all. Memory budget while
training projectors: backbone fp16 ~1 GB + cached tensors + 8-bit Adam on ~2 M params ≈
well under 6 GB.

---

## 4. Staged roadmap — each stage is ONE demonstrable end-to-end wire

Mirrors your TTS method: prove the wire by overfitting one example, then scale to a small
corpus. Every stage has an objective, honest success bar, and data source.

| Stage | Wire | Objective | Data (local-first) | Success bar |
|-------|------|-----------|--------------------|-------------|
| **M0** | text→text | baseline (done) | — | student chats |
| **M1** | text→voice | speak (done) | SAPI clips | reproduces trained utterance |
| **M2** | voice→text | **listen (ASR)** ✅ DONE | SAPI: wav + known transcript | ✅ overfit clip0 → transcribes "the quick brown fox..." from audio alone (proj-only, 1.27 GB) |
| **M3** | image→text | **see (caption)** ✅ DONE | handful of images + captions | ✅ overfit img0 → "a red circle on a white background" from patches alone (proj-only, 1.81 GB) |
| **M4** | image+text→text | **fuse / visual thinking** ✅ DONE | image + Q→A triples | ✅ 4/4 VQA correct & image-dependent: red circle→"red/circle", blue square→"blue/square" |
| **M5** | voice→voice | **the "Nepal" loop** ✅ DONE (pipeline) | chain M2 + reason + M1 | ✅ unified omni_infer.py: voice→text→reason + image→text all through ONE loop. Voice-out wired; reasoning quality bounded by 0.5B |
| **M6** | (stretch) visual-CoT | reason *through* vision tokens | synthetic reasoning-over-image | measurable grounding gain |

Notes:
- **M2 data is free:** you already generate speech with Windows SAPI (`make_corpus.py`).
  The *text you fed SAPI is the transcript label* — instant paired ASR data.
- **M3/M4 data:** start with a dozen hand-captioned images; scale with a small COCO subset.
- **M4 is where "visual thinking" appears:** the image patch-vectors sit in the same
  sequence as the text, so the model's attention reasons over them directly — seeing +
  thinking, no image *drawing* required.

---

## 5. Training recipe (per stage)

1. **Align (projector-only):** freeze everything, train the new projector with next-token
   CE on the text that describes the input (transcript for audio, caption for image).
   8-bit Adam, grad checkpointing, batch 1–3 — same rig as `train_tts.py`.
2. **Fuse (LoRA):** once each projector works alone, add LoRA (rank 8–16) on the backbone
   attention/MLP and fine-tune jointly on interleaved multimodal sequences. Keep encoders
   frozen. **Replay text-only data** each step to prevent language forgetting.
3. **Checkpoint every N steps** — the Windows GPU TDR watchdog can reset the driver under
   load (you already handle this in `train_tts_corpus.py`).

---

## 6. Sequence format (how modalities share one stream)

Reuse the marker pattern from `extend_vocab.py`. Add typed span markers:

```
<img_start> [196 vision vectors] <img_end>
<aud_in_start> [~N audio-in vectors] <aud_in_end>
... text tokens ...
<audio_start> [audio-out code tokens] <audio_end>
```

Input-side spans are *continuous embeddings* spliced into `inputs_embeds` (not token ids);
output-side audio is *discrete tokens* the model generates. The backbone attends across the
whole mixed sequence uniformly.

---

## 7. Hardware reality — what fits, what doesn't

| Task | 6 GB RTX 2060? |
|------|----------------|
| Run encoders + backbone for inference | ✅ (encoders can even be CPU / precomputed) |
| Train projectors on cached embeddings | ✅ easily |
| LoRA joint fine-tune (encoders frozen) | ✅ (batch 1–3, 8-bit Adam) |
| Full joint training from scratch | ❌ multi-GPU / datacenter |
| Bolt on an image *decoder* (drawing) | ⚠️ possible but heavy (diffusion); out of scope |

**Synergy with the long-context work:** multimodal sequences are *long* (a 384px image ≈
196 tokens, 10 s of audio ≈ hundreds). The YaRN + 8-bit-KV + chunked-prefill work in
`load_qwen.py` is exactly what keeps these fused sequences in memory. The two projects feed
each other.

---

## 8. Risks & mitigations

| Risk | Mitigation |
|------|-----------|
| Language ability forgotten when adding modalities | freeze backbone first; LoRA only; replay text data |
| Encoder space misaligned with backbone | projector-only alignment stage with enough pairs before fusing |
| Audio-in token explosion blows context | ×4 stride downsample in the audio projector |
| Data scarcity | synthesize locally: SAPI for audio(+free transcripts), rendered text-images, small public subsets |
| Windows GPU TDR reset mid-train | frequent checkpoints + resume loop (already in repo) |

---

## 9. Pragmatic alternative (capability today, no training)

If the goal is to *use* an omni model now rather than build one: **Qwen2.5-Omni** already
does see/hear/speak/text in one model. A quantized 3B build should fit this card via the
same GGUF/llama.cpp stack the benchmarks use. Build-your-own (this plan) is the *learning*
path; running Qwen-Omni is the *product* path. They're complementary.

---

## 10. Recommended first move

**Stage M2 (listening).** It reuses the most existing code (`audio_codec.py` structure,
`train_tts.py` loop, SAPI corpus) and its labels are free (the SAPI input text). One
overfit clip that the model transcribes proves the "ears" wire end-to-end — the exact
symmetric twin of the "mouth" you already built. From there, M3 (seeing) is the same shape
with a ViT instead of Whisper.
```
new files this would add:
  audio_in_encoder.py   # frozen Whisper encoder + cache
  vision_encoder.py     # frozen SigLIP + cache
  projectors.py         # the small trainable MLPs
  omni_model.py         # splice embeddings + backbone + routing
  omni_data.py          # build mixed-modality sequences (extends tts_data.py)
  train_omni.py         # projector/LoRA training (extends train_tts.py)
  omni_infer.py         # unified any-to-any inference loop
```
