"""Train the LM to emit VQ image tokens from a text prompt. Short sequences
(~75 tokens) so this is fast and light. Same joint/minibatch pattern as audio."""
import os, time, random, math
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import bitsandbytes as bnb
from image_codec import ImageCodec
from img_data import load_dataset

MODEL_DIR = r"A:\aimodel\tts-student-img"
DEV = "cuda"
LR = 5e-4
EPOCHS = int(os.environ.get("IMG_EPOCHS", "60"))
BATCH = 16
LOG_EVERY = 25
SAVE_EVERY = 100


def masked_ce(logits, ids, mask):
    logits = logits[:, :-1, :].float().squeeze(0)
    targets = ids[:, 1:].squeeze(0)
    m = mask[:, 1:].bool().squeeze(0)
    return F.cross_entropy(logits[m], targets[m])


def main():
    random.seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR); cfg = AutoConfig.from_pretrained(MODEL_DIR)
    codec = ImageCodec(device=DEV)
    ds = load_dataset(tok, codec, cfg)
    del codec; torch.cuda.empty_cache()
    ex = [(e["ids"].to(DEV), e["mask"].to(DEV)) for e in ds]
    n = len(ex); spe = max(1, n // BATCH); total = EPOCHS * spe
    print(f"[data] {n} pairs | batch {BATCH} | {total} steps", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV)
    model.config.use_cache = False; model.train()
    print(f"[load] VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    opt = bnb.optim.Adam8bit(model.parameters(), lr=LR)

    def save(tag):
        model.config.use_cache = True
        model.save_pretrained(MODEL_DIR); tok.save_pretrained(MODEL_DIR)
        model.config.use_cache = False
        print(f"[save] {tag}", flush=True)

    order, t0 = [], time.time()
    for step in range(1, total + 1):
        if len(order) < BATCH:
            order = list(range(n)); random.shuffle(order)
        batch = [ex[i] for i in order[:BATCH]]; order = order[BATCH:]
        opt.zero_grad(); lv = 0.0
        for ids, mask in batch:
            loss = masked_ce(model(ids).logits, ids, mask) / len(batch)
            loss.backward(); lv += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % LOG_EVERY == 0 or step == 1:
            print(f"  step {step:4d}/{total} | loss {lv:.4f} | ppl {math.exp(min(lv,20)):7.2f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB "
                  f"| {step/(time.time()-t0):.2f} it/s", flush=True)
        if step % SAVE_EVERY == 0:
            save(f"step{step}")
    print(f"[train] done, final loss {lv:.4f}", flush=True); save("final")


if __name__ == "__main__":
    main()
