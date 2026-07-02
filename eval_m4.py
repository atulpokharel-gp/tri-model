"""Evaluate the M4 fusion projector from its checkpoint in a fresh (short) process,
so a training-time TDR reset can't cost us the result."""
import os
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vision_encoder import VisionEncoder
from projectors import VisionProjector
from train_m4_fuse import DATA, PROMPT, BACKBONE, CKPT, DEV, embed_text


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV).eval()
    proj = VisionProjector().to(DEV).float()
    proj.load_state_dict(torch.load(CKPT)); proj.eval()

    enc = VisionEncoder(device=DEV)
    cache = {p: enc.encode(p).to(DEV) for p in {d[0] for d in DATA}}
    del enc; torch.cuda.empty_cache()

    pre_emb = model.get_input_embeddings()(
        tok(PROMPT, return_tensors="pt").input_ids.to(DEV))[0]
    n_ok = 0
    for img_path, q, gold in DATA:
        v = proj(cache[img_path]).half()
        q_emb, _ = embed_text(model, tok, f"\nQ: {q}\nA: ")
        ctx = torch.cat([pre_emb, v, q_emb], dim=0)[None]
        out = model.generate(inputs_embeds=ctx, max_new_tokens=6, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0], skip_special_tokens=True).strip()
        ok = gold.lower() in ans.lower(); n_ok += ok
        print(f"  {os.path.basename(img_path)} | {q:32s} -> {ans!r:12s} (want {gold!r}) {'OK' if ok else 'X'}")
    print(f"\n[result] {n_ok}/{len(DATA)} correct -- fusion "
          f"{'WORKS: answers track the image' if n_ok==len(DATA) else 'partial'}")


if __name__ == "__main__":
    main()
