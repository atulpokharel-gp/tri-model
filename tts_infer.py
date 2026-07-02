"""
Inference: text -> the model NATIVELY emits audio tokens -> real .wav

    prompt text + <audio_start>  --model.generate-->  [audio ids...] <audio_end>
                                 --unflatten + EnCodec decode-->  waveform

This is the payoff: the language model itself produces the sound. The codec is
only a decoder that turns the model's emitted tokens back into a waveform.

Usage:
    python tts_infer.py "the quick brown fox jumps over the lazy dog" out.wav
"""
import os, sys
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from audio_codec import AudioCodec
from tts_data import PROMPT_TMPL

MODEL_DIR = os.environ.get("TTS_MODEL", r"A:\aimodel\tts-student")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def synth(text, out_path, greedy=True, max_new=700):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    base, a_start, a_end = cfg.audio_base_id, cfg.audio_start_id, cfg.audio_end_id
    n_audio_ids = a_start - base   # size of the audio-code id block

    prompt = tok(PROMPT_TMPL.format(text=text.strip()), add_special_tokens=False).input_ids
    ids = torch.tensor([prompt + [a_start]], dtype=torch.long, device=DEV)

    out = model.generate(
        ids,
        max_new_tokens=max_new,
        min_new_tokens=40,
        do_sample=not greedy,
        temperature=0.8 if not greedy else None,
        eos_token_id=a_end,          # stop when the model emits <audio_end>
        pad_token_id=a_end,
    )
    gen = out[0, ids.shape[1]:].tolist()          # tokens after <audio_start>
    if a_end in gen:
        gen = gen[:gen.index(a_end)]
    # keep only valid audio-code ids (drop any stray text tokens)
    audio_ids = [i for i in gen if base <= i < base + n_audio_ids]
    print(f"[gen] {len(gen)} tokens emitted, {len(audio_ids)} valid audio ids "
          f"({len(audio_ids)//2} frames ~= {len(audio_ids)//2/75:.2f}s)")
    if len(audio_ids) < 2:
        print("[warn] model emitted no usable audio — needs more training.")
        return

    codec = AudioCodec(device=DEV)
    codes = codec.ids_to_codes(audio_ids, base=base)
    wav = codec.decode(codes)
    codec.save_wav(out_path, wav)
    print(f"[out] wrote {out_path}  ({len(wav)} samples, {len(wav)/24000:.2f}s)")


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "the quick brown fox jumps over the lazy dog"
    out = sys.argv[2] if len(sys.argv) > 2 else r"A:\aimodel\samples\generated.wav"
    synth(text, out)
