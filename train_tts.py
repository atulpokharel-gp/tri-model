"""
Scaffold training: teach the extended model to emit audio tokens.

Milestone = OVERFIT one clip: drive the loss on the audio tokens toward zero so
the model can reproduce a specific utterance from its text. That proves every
wire end-to-end (vocab -> embeddings -> loss -> gradients into the new rows).
Scaling to many clips (real TTS) reuses this loop verbatim with more data.

Fits 6.4 GB: build the audio data first, free the codec, then train the 0.5B
model in bf16 with 8-bit Adam + gradient checkpointing, batch=1.
"""
import os, time
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import bitsandbytes as bnb
from audio_codec import AudioCodec
from tts_data import load_dataset

MODEL_DIR = r"A:\aimodel\tts-student"
DEV = "cuda"
LR = 3e-4
STEPS = 150
LOG_EVERY = 20
SAVE_EVERY = 30   # checkpoint often — Windows GPU driver can TDR-reset under load


def masked_ce(logits, ids, mask):
    # predict token i+1 from position i
    logits = logits[:, :-1, :].float().squeeze(0)   # [L-1, V]
    targets = ids[:, 1:].squeeze(0)                  # [L-1]
    m = mask[:, 1:].bool().squeeze(0)                # [L-1]
    return F.cross_entropy(logits[m], targets[m])


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)

    # 1) build audio data on GPU, then release the codec to free VRAM
    codec = AudioCodec(device=DEV)
    ds = load_dataset(tok, codec, cfg, device="cpu")
    assert ds, "no (wav,txt) pairs found in samples/"
    del codec
    torch.cuda.empty_cache()
    print(f"[data] {len(ds)} example(s); overfitting on {os.path.basename(ds[0]['path'])}")

    # 2) load model for training
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    print(f"[load] VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

    opt = bnb.optim.Adam8bit(model.parameters(), lr=LR)

    # train on ALL (text,wav) pairs found — the model learns to emit the right
    # utterance conditioned on the prompt text (round-robin one clip per step).
    examples = [(e["ids"].to(DEV), e["mask"].to(DEV)) for e in ds]
    print(f"[train] {len(examples)} clip(s): "
          + ", ".join(f"{e['text']!r}" for e in ds), flush=True)

    def checkpoint(tag):
        was_cache = model.config.use_cache
        model.config.use_cache = True
        model.save_pretrained(MODEL_DIR)
        tok.save_pretrained(MODEL_DIR)
        model.config.use_cache = was_cache
        print(f"[save] {tag} -> {MODEL_DIR}", flush=True)

    t0 = time.time()
    for step in range(1, STEPS + 1):
        # JOINT objective: accumulate gradients over ALL clips before stepping,
        # so the model minimizes both at once instead of oscillating between them.
        opt.zero_grad()
        loss_val = 0.0
        for ids, mask in examples:
            loss = masked_ce(model(ids).logits, ids, mask) / len(examples)
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % LOG_EVERY == 0 or step == 1:
            import math
            print(f"  step {step:4d} | loss {loss_val:.4f} | ppl {math.exp(loss_val):8.2f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB "
                  f"| {step/(time.time()-t0):.1f} it/s", flush=True)
        # periodic checkpoint once converged, so a late crash can't lose the model
        if step % SAVE_EVERY == 0 and loss_val < 0.5:
            checkpoint(f"step{step}")
    print(f"[train] done in {time.time()-t0:.1f}s, final loss {loss_val:.4f}", flush=True)
    checkpoint("final")


if __name__ == "__main__":
    main()
