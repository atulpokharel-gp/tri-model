"""
M3 milestone: give the model EYES. Prove the image->text wire end-to-end by
overfitting ONE image -- freeze the backbone, train only the vision projector,
until the model captions the image it sees.

Sequence fed to the backbone (as inputs_embeds):

  [ "Describe the image.\nImage: " ]  [ projected patch vectors ]  [ "\nCaption: " ]  [ TARGET caption ]
  |------------------ loss masked (-100) ------------------------------------------|  |--- CE loss ---|

Only the VisionProjector gets gradients. If the model then captions the image
from patch vectors alone, the "eyes" wire works -- the input half of "visual
thinking" (reasoning over image vectors in-sequence, no pixels drawn).
"""
import os, time, math
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vision_encoder import VisionEncoder
from projectors import VisionProjector

BACKBONE = r"A:\aimodel\distilled-student"
IMG = r"A:\aimodel\samples\img0.png"
TXT = r"A:\aimodel\samples\img0.txt"
DEV = "cuda"
STEPS = 250
LR = 3e-4
PROMPT = "Describe the image.\nImage: "
SEP = "\nCaption: "


def embed_text(model, tok, text, add_special=False):
    ids = tok(text, return_tensors="pt", add_special_tokens=add_special).input_ids.to(DEV)
    return model.get_input_embeddings()(ids)[0], ids[0]


def main():
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1) frozen eyes: encode the image once
    enc = VisionEncoder(device=DEV)
    patch_emb = enc.encode(IMG).to(DEV)                       # [196, 768]
    del enc; torch.cuda.empty_cache()
    with open(TXT, encoding="utf-8") as f:
        caption = f.read().strip()
    print(f"[data] image -> {tuple(patch_emb.shape)} patches | target={caption!r}")

    # 2) trainable bridge
    proj = VisionProjector().to(DEV).float()
    opt = torch.optim.AdamW(proj.parameters(), lr=LR)
    print(f"[proj] VisionProjector: {sum(p.numel() for p in proj.parameters())/1e6:.2f} M params")

    pre_emb, _ = embed_text(model, tok, PROMPT, add_special=True)
    sep_emb, _ = embed_text(model, tok, SEP)
    tgt_emb, tgt_ids = embed_text(model, tok, caption + tok.eos_token)

    def build_seq():
        v = proj(patch_emb).half()                            # [196, 896]
        seq = torch.cat([pre_emb, v, sep_emb, tgt_emb], dim=0)[None]
        n_ctx = pre_emb.shape[0] + v.shape[0] + sep_emb.shape[0]
        labels = torch.full((seq.shape[1],), -100, device=DEV, dtype=torch.long)
        labels[n_ctx:] = tgt_ids
        return seq, labels[None]

    print(f"\n[before] {caption_img(model, tok, proj, patch_emb, pre_emb, sep_emb)!r}")

    print(f"\n[train] overfit 1 image, {STEPS} steps, projector-only")
    t0 = time.time()
    for step in range(1, STEPS + 1):
        seq, labels = build_seq()
        out = model(inputs_embeds=seq, labels=labels)
        opt.zero_grad(); out.loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == 1:
            print(f"  step {step:3d} | loss {out.loss.item():.4f} "
                  f"| ppl {math.exp(min(out.loss.item(),20)):7.2f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    print(f"[train] done in {time.time()-t0:.1f}s")

    print(f"\n[after]  {caption_img(model, tok, proj, patch_emb, pre_emb, sep_emb)!r}")
    torch.save(proj.state_dict(), r"A:\aimodel\vision_projector.pt")
    print("[save] vision_projector.pt")


@torch.no_grad()
def caption_img(model, tok, proj, patch_emb, pre_emb, sep_emb):
    v = proj(patch_emb).half()
    ctx = torch.cat([pre_emb, v, sep_emb], dim=0)[None]
    out = model.generate(inputs_embeds=ctx, max_new_tokens=32, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True).strip()


if __name__ == "__main__":
    main()
