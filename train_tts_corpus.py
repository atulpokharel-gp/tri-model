"""
Corpus trainer: move from memorizing clips to (attempting) general text->speech.

Difference from train_tts.py: many clips, so we sample a MINIBATCH per step
(gradient accumulation over the batch) and run many epochs — real SGD, not
full-batch overfit. Periodic checkpoints guard against the Windows GPU TDR reset.

Then run tts_infer.py on the HELD-OUT phrases to see whether it can speak text
it never trained on. Honest expectation at 0.5B + 25 clips: crude at best — this
demonstrates the pipeline and how data-hungry generalization is.
"""
import os, time, random, math
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import bitsandbytes as bnb
from audio_codec import AudioCodec
from tts_data import load_dataset

MODEL_DIR = os.environ.get("TTS_MODEL", r"A:\aimodel\tts-student-corpus")
CORPUS_DIR = os.environ.get("TTS_CORPUS", r"A:\aimodel\corpus\train")
DEV = "cuda"
LR = float(os.environ.get("TTS_LR", "8e-4"))   # aggressive LR — clipped grads
EPOCHS = int(os.environ.get("TTS_EPOCHS", "100"))
BATCH = int(os.environ.get("TTS_BATCH", "3"))  # small step -> under GPU TDR watchdog
LOG_EVERY = 20
SAVE_EVERY = 20      # checkpoint often; a retry loop resumes from the last save
SEED = 1234


def masked_ce(logits, ids, mask):
    logits = logits[:, :-1, :].float().squeeze(0)
    targets = ids[:, 1:].squeeze(0)
    m = mask[:, 1:].bool().squeeze(0)
    return F.cross_entropy(logits[m], targets[m])


def main():
    random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)

    codec = AudioCodec(device=DEV)
    ds = load_dataset(tok, codec, cfg, sample_dir=CORPUS_DIR, device="cpu")
    assert ds, f"no clips in {CORPUS_DIR}"
    del codec
    torch.cuda.empty_cache()
    examples = [(e["ids"].to(DEV), e["mask"].to(DEV)) for e in ds]
    n = len(examples)
    steps_per_epoch = max(1, n // BATCH)
    total_steps = EPOCHS * steps_per_epoch
    print(f"[data] {n} clips | batch {BATCH} | {steps_per_epoch} steps/epoch "
          f"| {total_steps} total steps", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV)
    model.config.use_cache = False
    # grad checkpointing OFF: we have VRAM headroom (~5.7GB free, peak was ~3.9GB)
    # and dropping the backward recompute makes each step ~1.5-2x faster.
    model.train()
    print(f"[load] VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    opt = bnb.optim.Adam8bit(model.parameters(), lr=LR)

    def checkpoint(tag):
        model.config.use_cache = True
        model.save_pretrained(MODEL_DIR); tok.save_pretrained(MODEL_DIR)
        model.config.use_cache = False
        print(f"[save] {tag} -> {MODEL_DIR}", flush=True)

    order = []
    def next_batch():
        nonlocal order
        if len(order) < BATCH:
            order = list(range(n)); random.shuffle(order)
        picks, order = order[:BATCH], order[BATCH:]
        return [examples[i] for i in picks]

    t0 = time.time()
    step = 0
    for _ in range(total_steps):
        step += 1
        opt.zero_grad()
        loss_val = 0.0
        batch = next_batch()
        for ids, mask in batch:
            loss = masked_ce(model(ids).logits, ids, mask) / len(batch)
            loss.backward()
            loss_val += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % LOG_EVERY == 0 or step == 1:
            print(f"  step {step:4d}/{total_steps} | ep {step//steps_per_epoch:2d} "
                  f"| loss {loss_val:.4f} | ppl {math.exp(min(loss_val,20)):8.2f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB "
                  f"| {step/(time.time()-t0):.2f} it/s", flush=True)
        if step % SAVE_EVERY == 0:
            checkpoint(f"step{step}")
    print(f"[train] done in {time.time()-t0:.1f}s, final loss {loss_val:.4f}", flush=True)
    checkpoint("final")


if __name__ == "__main__":
    main()
