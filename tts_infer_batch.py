"""Batch inference: load the model ONCE, synthesize many phrases. Much faster
than calling tts_infer.py per line (which reloads the 1GB model every time)."""
import os, sys
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from audio_codec import AudioCodec
from tts_data import PROMPT_TMPL

MODEL_DIR = os.environ.get("TTS_MODEL", r"A:\aimodel\tts-student-small")
OUT_DIR = os.environ.get("TTS_OUT", r"A:\aimodel\samples\small")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

PHRASES = [
    "the cat sat on the mat",
    "hello there my friend",
    "the red car is fast",
    "please close the door",
    "i want a cup of tea",
    "my name is atul",
]
if len(sys.argv) > 1:
    PHRASES = sys.argv[1:]


@torch.no_grad()
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    base, a_start, a_end = cfg.audio_base_id, cfg.audio_start_id, cfg.audio_end_id
    n_audio_ids = a_start - base
    codec = AudioCodec(device=DEV)
    print(f"[batch] model+codec loaded, {len(PHRASES)} phrases", flush=True)

    for i, text in enumerate(PHRASES):
        prompt = tok(PROMPT_TMPL.format(text=text.strip()), add_special_tokens=False).input_ids
        ids = torch.tensor([prompt + [a_start]], dtype=torch.long, device=DEV)
        out = model.generate(ids, max_new_tokens=700, min_new_tokens=20,
                             do_sample=False, eos_token_id=a_end, pad_token_id=a_end)
        gen = out[0, ids.shape[1]:].tolist()
        stopped = a_end in gen
        if stopped:
            gen = gen[:gen.index(a_end)]
        audio_ids = [t for t in gen if base <= t < base + n_audio_ids]
        path = os.path.join(OUT_DIR, f"gen_{i:02d}.wav")
        if len(audio_ids) >= 2:
            wav = codec.decode(codec.ids_to_codes(audio_ids, base=base))
            codec.save_wav(path, wav)
        dur = len(audio_ids) // 2 / 75
        print(f"  [{i}] {'STOP ' if stopped else 'CAP! '} {len(audio_ids):3d} ids "
              f"~{dur:.2f}s | {text!r} -> {os.path.basename(path)}", flush=True)


if __name__ == "__main__":
    main()
