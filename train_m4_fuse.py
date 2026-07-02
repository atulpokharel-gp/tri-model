"""
M4 milestone: FUSE modalities -> "visual thinking". Put an image AND a text
question in one sequence and train the model to ANSWER about the image (not just
caption it). Two images with opposite attributes force the answer to depend on
WHICH image is in the sequence -- proving the model reasons over the image
vectors, not memorizing a fixed string.

Sequence per example:

  [ "Look and answer.\nImage: " ] [ patches ] [ "\nQ: <question>\nA: " ] [ TARGET answer ]
  |----------------------------- masked (-100) -----------------------|  |--- CE loss ---|

Train set (one shared VisionProjector over both images):
  img0 red circle : "What color..." -> red    "What shape..." -> circle
  img1 blue square: "What color..." -> blue   "What shape..." -> square

Success = all four answered correctly. Because the same weights give red/circle
for img0 but blue/square for img1, the answer is driven by the pixels = fusion.
"""
import os, time, math, random
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vision_encoder import VisionEncoder
from projectors import VisionProjector

BACKBONE = r"A:\aimodel\distilled-student"
DEV = "cuda"
STEPS = 200       # single-example SGD -> ~50 exposures/pair; resumable across TDR resets
LR = 3e-4
CKPT = r"A:\aimodel\vision_projector_vqa.pt"
STEPFILE = r"A:\aimodel\vision_projector_vqa.step"
PROMPT = "Look and answer.\nImage: "
random.seed(0)

DATA = [
    (r"A:\aimodel\samples\img0.png", "What color is the shape?", "red"),
    (r"A:\aimodel\samples\img0.png", "What shape is in the image?", "circle"),
    (r"A:\aimodel\samples\img1.png", "What color is the shape?", "blue"),
    (r"A:\aimodel\samples\img1.png", "What shape is in the image?", "square"),
]


def embed_text(model, tok, text, add_special=False):
    ids = tok(text, return_tensors="pt", add_special_tokens=add_special).input_ids.to(DEV)
    return model.get_input_embeddings()(ids)[0], ids[0]


def main():
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # frozen eyes: encode both images once, cache patch vectors
    enc = VisionEncoder(device=DEV)
    patch_cache = {p: enc.encode(p).to(DEV) for p in {d[0] for d in DATA}}
    del enc; torch.cuda.empty_cache()
    print(f"[data] {len(DATA)} VQA pairs over {len(patch_cache)} images")

    proj = VisionProjector().to(DEV).float()
    # resume from checkpoint if a previous (possibly TDR-interrupted) run left one
    start_step = 0
    if os.path.exists(CKPT):
        proj.load_state_dict(torch.load(CKPT))
        start_step = int(open(STEPFILE).read()) if os.path.exists(STEPFILE) else 0
        print(f"[resume] loaded {CKPT} @ step {start_step}")
    opt = torch.optim.AdamW(proj.parameters(), lr=LR)
    pre_emb, _ = embed_text(model, tok, PROMPT, add_special=True)

    def build(img_path, question, answer):
        v = proj(patch_cache[img_path]).half()
        q_emb, _ = embed_text(model, tok, f"\nQ: {question}\nA: ")
        a_emb, a_ids = embed_text(model, tok, answer + tok.eos_token)
        seq = torch.cat([pre_emb, v, q_emb, a_emb], dim=0)[None]
        n_ctx = pre_emb.shape[0] + v.shape[0] + q_emb.shape[0]
        labels = torch.full((seq.shape[1],), -100, device=DEV, dtype=torch.long)
        labels[n_ctx:] = a_ids
        return seq, labels[None]

    def checkpoint(step):
        torch.save(proj.state_dict(), CKPT)
        open(STEPFILE, "w").write(str(step))

    # single-example SGD: each step is ONE small forward/backward -> short GPU
    # bursts (like M2/M3, which completed) instead of a 4x burst that trips TDR.
    order = list(range(len(DATA)))
    print(f"\n[train] to step {STEPS}, single-example SGD, projector-only "
          f"(resumable; ctrl of TDR)")
    t0 = time.time()
    for step in range(start_step + 1, STEPS + 1):
        if (step - 1) % len(DATA) == 0:
            random.shuffle(order)
        img_path, q, a = DATA[order[(step - 1) % len(DATA)]]
        seq, labels = build(img_path, q, a)
        loss = model(inputs_embeds=seq, labels=labels).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == start_step + 1:
            print(f"  step {step:3d} | loss {loss.item():.4f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
            checkpoint(step)                          # frequent, unconditional saves
    checkpoint(STEPS)
    print(f"[train] reached step {STEPS} in {time.time()-t0:.1f}s -> {CKPT}", flush=True)


@torch.no_grad()
def ask_all(model, tok, proj, patch_cache):
    pre_emb, _ = embed_text(model, tok, PROMPT, add_special=True)
    n_ok = 0
    for img_path, q, gold in DATA:
        v = proj(patch_cache[img_path]).half()
        q_emb, _ = embed_text(model, tok, f"\nQ: {q}\nA: ")
        ctx = torch.cat([pre_emb, v, q_emb], dim=0)[None]
        out = model.generate(inputs_embeds=ctx, max_new_tokens=6, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0], skip_special_tokens=True).strip()
        ok = gold.lower() in ans.lower()
        n_ok += ok
        tag = os.path.basename(img_path)
        print(f"    {tag} | {q:32s} -> {ans!r:12s} (want {gold!r}) {'OK' if ok else 'X'}")
    return n_ok


if __name__ == "__main__":
    main()
