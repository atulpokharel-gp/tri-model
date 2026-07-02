"""text -> the LM natively emits image tokens -> decode to a PNG."""
import os, sys
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from image_codec import ImageCodec, save_img, N_TOKENS
from img_data import PROMPT_TMPL

MODEL_DIR = r"A:\aimodel\tts-student-img"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def main():
    prompts = sys.argv[1:] or ["a red circle", "a blue square", "a green triangle",
                               "a yellow diamond", "a white cross"]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    base, a, b = cfg.img_base_id, cfg.img_start_id, cfg.img_end_id
    codec = ImageCodec(device=DEV)
    os.makedirs(r"A:\aimodel\samples\img_gen", exist_ok=True)
    for i, text in enumerate(prompts):
        p = tok(PROMPT_TMPL.format(text=text), add_special_tokens=False).input_ids
        ids = torch.tensor([p + [a]], device=DEV)
        # image is a fixed 64-token grid: generate exactly N_TOKENS image codes
        out = model.generate(ids, max_new_tokens=N_TOKENS + 2, min_new_tokens=N_TOKENS,
                             do_sample=False, eos_token_id=b, pad_token_id=b)
        gen = out[0, ids.shape[1]:].tolist()
        img_ids = [t for t in gen if base <= t < base + 256][:N_TOKENS]
        path = fr"A:\aimodel\samples\img_gen\gen_{i}.png"
        if len(img_ids) == N_TOKENS:
            save_img(path, codec.decode(codec.ids_to_codes(img_ids, base)))
            print(f"[gen] {text!r} -> {len(img_ids)} codes -> {path}")
        else:
            print(f"[warn] {text!r}: got {len(img_ids)}/{N_TOKENS} image codes")


if __name__ == "__main__":
    main()
