"""
Build training examples: (text, wav) -> one token sequence + loss mask.

Layout of a single example (all as integer ids):

    [ prompt text tokens ]  <audio_start>  [ flat audio ids ]  <audio_end>
    |------ mask = 0 -----|  |------------- mask = 1 --------------------|

Loss is computed ONLY on the audio region (+ the start/end markers) — exactly
the masking idea from distill.py, just with audio tokens as the target. The
model reads text and learns to continue with the codec tokens that reconstruct
the spoken waveform.
"""
import glob
import os
import torch
from audio_codec import AudioCodec

PROMPT_TMPL = "Speak this text aloud: {text}\n"   # simple, fixed conditioning


def build_example(tok, codec, text, wav_path, cfg, device="cpu"):
    base = cfg.audio_base_id
    a_start = cfg.audio_start_id
    a_end = cfg.audio_end_id

    prompt_ids = tok(PROMPT_TMPL.format(text=text.strip()),
                     add_special_tokens=False).input_ids

    wav = codec.load_wav(wav_path)
    codes = codec.encode(wav)                       # [n_codebooks, T]
    audio_ids = codec.codes_to_ids(codes, base=base)

    ids = prompt_ids + [a_start] + audio_ids + [a_end]
    mask = [0] * len(prompt_ids) + [1] * (1 + len(audio_ids) + 1)

    ids = torch.tensor(ids, dtype=torch.long, device=device)[None]        # [1, L]
    mask = torch.tensor(mask, dtype=torch.long, device=device)[None]      # [1, L]
    return ids, mask


def load_dataset(tok, codec, cfg, sample_dir=r"A:\aimodel\samples", device="cpu"):
    """each .wav paired with a same-stem .txt in sample_dir."""
    examples = []
    for wav_path in sorted(glob.glob(os.path.join(sample_dir, "*.wav"))):
        if wav_path.endswith("_roundtrip.wav"):
            continue
        txt_path = os.path.splitext(wav_path)[0] + ".txt"
        if not os.path.exists(txt_path):
            continue
        with open(txt_path, encoding="utf-8") as f:
            text = f.read()
        ids, mask = build_example(tok, codec, text, wav_path, cfg, device)
        examples.append({"path": wav_path, "text": text.strip(),
                         "ids": ids, "mask": mask})
    return examples


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
    from transformers import AutoTokenizer, AutoConfig
    D = r"A:\aimodel\tts-student"
    tok = AutoTokenizer.from_pretrained(D)
    cfg = AutoConfig.from_pretrained(D)
    codec = AudioCodec(device="cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(tok, codec, cfg)
    for ex in ds:
        L = ex["ids"].shape[1]
        n_audio = int(ex["mask"].sum()) - 2
        print(f"[ex] {os.path.basename(ex['path'])}: {L} tokens "
              f"({n_audio} audio) | text={ex['text']!r}")
    print(f"[data] {len(ds)} example(s) built, base_id={cfg.audio_base_id}, "
          f"start={cfg.audio_start_id}, end={cfg.audio_end_id}")
