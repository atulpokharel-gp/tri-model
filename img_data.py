"""(text, image) -> token sequence + loss mask, for LM text->image training.

    [ prompt tokens ] <img_start> [ 64 image code ids ] <img_end>
    |--- mask 0 ----| |----------- mask 1 ---------------------|
"""
import glob, os
import torch
from image_codec import ImageCodec, load_img

PROMPT_TMPL = "Draw this: {text}\n"


def build_example(tok, codec, text, img_path, cfg):
    base, a, b = cfg.img_base_id, cfg.img_start_id, cfg.img_end_id
    prompt = tok(PROMPT_TMPL.format(text=text.strip()), add_special_tokens=False).input_ids
    codes = codec.encode(load_img(img_path))
    img_ids = codec.codes_to_ids(codes, base)
    ids = prompt + [a] + img_ids + [b]
    mask = [0] * len(prompt) + [1] * (1 + len(img_ids) + 1)
    return (torch.tensor(ids)[None], torch.tensor(mask)[None])


def load_dataset(tok, codec, cfg, img_dir=r"A:\aimodel\img_corpus"):
    out = []
    for p in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
        txt = os.path.splitext(p)[0] + ".txt"
        if not os.path.exists(txt):
            continue
        with open(txt) as f:
            text = f.read()
        ids, mask = build_example(tok, codec, text, p, cfg)
        out.append({"path": p, "text": text.strip(), "ids": ids, "mask": mask})
    return out


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
    from transformers import AutoTokenizer, AutoConfig
    D = r"A:\aimodel\tts-student-img"
    tok = AutoTokenizer.from_pretrained(D); cfg = AutoConfig.from_pretrained(D)
    codec = ImageCodec(device="cuda")
    ds = load_dataset(tok, codec, cfg)
    print(f"[data] {len(ds)} pairs, seq len {ds[0]['ids'].shape[1]}, "
          f"e.g. {ds[0]['text']!r}")
