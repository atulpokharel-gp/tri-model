"""Give the LM eyes: extend vocabulary with 256 VQ-VAE image-code tokens +
<img_start>/<img_end>. Same idea as extend_vocab.py, different modality."""
import os, sys
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from image_codec import K

SRC = r"A:\aimodel\distilled-student"
DST = sys.argv[1] if len(sys.argv) > 1 else r"A:\aimodel\tts-student-img"
IMG_START, IMG_END = "<img_start>", "<img_end>"


def main():
    tok = AutoTokenizer.from_pretrained(SRC)
    model = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.bfloat16)
    base = len(tok)
    new = [f"<img_{c}>" for c in range(K)] + [IMG_START, IMG_END]
    tok.add_tokens(new, special_tokens=True)
    assert tok.convert_tokens_to_ids("<img_0>") == base
    assert tok.convert_tokens_to_ids(IMG_START) == base + K
    model.resize_token_embeddings(len(tok))
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        mean = emb[:base].mean(0, keepdim=True); std = emb[:base].std().item()
        emb[base:] = mean + torch.randn_like(emb[base:]) * std * 0.1
    model.config.img_base_id = base
    model.config.img_start_id = base + K
    model.config.img_end_id = base + K + 1
    model.save_pretrained(DST); tok.save_pretrained(DST)
    print(f"[vocab] {base} -> {len(tok)} | img_base {base} start {base+K} end {base+K+1}")
    print(f"[save] {DST}")


if __name__ == "__main__":
    main()
