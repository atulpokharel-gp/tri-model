"""
Neural audio codec wrapper (EnCodec 24kHz) — the "mouth" of the TTS model.

Turns a waveform into a short sequence of discrete integers and back:

    wav (24000 floats/sec)  --encode-->  codes [n_codebooks, T]  --decode-->  wav

At bandwidth=1.5 kbps EnCodec uses 2 codebooks of size 1024, ~75 frames/sec.
So 1 second of audio ~= 150 discrete tokens. Those integers become new
"words" in the language model's vocabulary (see extend_vocab.py).

I/O uses only scipy (torchaudio/librosa are not installed here).
"""
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import EncodecModel, AutoProcessor

CODEC_ID = "facebook/encodec_24khz"
SR = 24000            # EnCodec 24kHz sample rate
BANDWIDTH = 1.5       # kbps -> 2 codebooks
N_CODEBOOKS = 2
CODEBOOK_SIZE = 1024

# --- global-id layout shared with the language model ---------------------
# Audio code (cb, code) maps to a single integer id: AUDIO_BASE + cb*1024 + code.
# AUDIO_BASE is the model's original vocab size; set by extend_vocab.py and
# imported where needed. Kept here so encode/decode can (un)flatten to ids.
AUDIO_BASE = 151936   # == Qwen2-0.5B vocab_size


class AudioCodec:
    def __init__(self, device="cuda"):
        self.device = device
        self.model = EncodecModel.from_pretrained(CODEC_ID).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(CODEC_ID)

    # ---- file <-> float mono @ 24k -------------------------------------
    @staticmethod
    def load_wav(path):
        sr, data = wavfile.read(path)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        else:
            data = data.astype(np.float32)
        if data.ndim == 2:            # stereo -> mono
            data = data.mean(axis=1)
        if sr != SR:                  # resample to 24k
            from math import gcd
            g = gcd(sr, SR)
            data = resample_poly(data, SR // g, sr // g)
        return data.astype(np.float32)

    @staticmethod
    def save_wav(path, wav):
        wav = np.clip(wav, -1.0, 1.0)
        wavfile.write(path, SR, (wav * 32767.0).astype(np.int16))

    # ---- waveform <-> discrete codes -----------------------------------
    @torch.no_grad()
    def encode(self, wav):
        """float mono @24k -> LongTensor codes [n_codebooks, T]"""
        inputs = self.proc(raw_audio=wav, sampling_rate=SR, return_tensors="pt")
        iv = inputs["input_values"].to(self.device)
        pm = inputs.get("padding_mask")
        pm = pm.to(self.device) if pm is not None else None
        enc = self.model.encode(iv, pm, bandwidth=BANDWIDTH)
        # audio_codes: [n_chunks, B, n_codebooks, T]; single chunk here
        codes = enc.audio_codes[0, 0]           # [n_codebooks, T]
        self._last_scales = enc.audio_scales
        self._last_pm = pm
        return codes.cpu()

    @torch.no_grad()
    def decode(self, codes):
        """LongTensor codes [n_codebooks, T] -> float mono waveform @24k"""
        codes = codes.to(self.device)[None, None]   # [1,1,nq,T]
        scales = getattr(self, "_last_scales", [None])
        pm = getattr(self, "_last_pm", None)
        out = self.model.decode(codes, scales, pm)
        wav = out.audio_values[0, 0].cpu().numpy()
        return wav

    # ---- codes <-> flat global ids for the language model --------------
    @staticmethod
    def codes_to_ids(codes, base=AUDIO_BASE):
        """[n_codebooks, T] -> flat python list, frame-interleaved:
        [cb0_t0, cb1_t0, cb0_t1, cb1_t1, ...]  each mapped to a global id."""
        nq, T = codes.shape
        ids = []
        for t in range(T):
            for cb in range(nq):
                ids.append(base + cb * CODEBOOK_SIZE + int(codes[cb, t]))
        return ids

    @staticmethod
    def ids_to_codes(ids, base=AUDIO_BASE, n_codebooks=N_CODEBOOKS):
        """inverse of codes_to_ids; tolerates a trailing partial frame."""
        usable = (len(ids) // n_codebooks) * n_codebooks
        arr = np.array(ids[:usable], dtype=np.int64).reshape(-1, n_codebooks).T  # [nq, T]
        arr = arr - base
        cb_offsets = (np.arange(n_codebooks) * CODEBOOK_SIZE)[:, None]
        arr = arr - cb_offsets
        arr = np.clip(arr, 0, CODEBOOK_SIZE - 1)   # guard against stray ids
        return torch.from_numpy(arr)


if __name__ == "__main__":
    # Round-trip self-test: prove the codec wire works with NO language model.
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    codec = AudioCodec(device=dev)
    src = sys.argv[1] if len(sys.argv) > 1 else r"A:\aimodel\samples\clip0.wav"
    wav = codec.load_wav(src)
    print(f"[in ] {src}  {len(wav)} samples = {len(wav)/SR:.2f}s @ {SR}Hz")

    codes = codec.encode(wav)
    print(f"[codes] shape {tuple(codes.shape)}  (n_codebooks, frames)  "
          f"= {codes.numel()} ints  -> ~{codes.shape[1]/ (len(wav)/SR):.0f} frames/sec")

    ids = codec.codes_to_ids(codes)
    print(f"[ids ] {len(ids)} flat token ids, range "
          f"[{min(ids)}, {max(ids)}]  (base {AUDIO_BASE})")

    codes2 = codec.ids_to_codes(ids)
    assert torch.equal(codes2, codes), "flatten/unflatten is not lossless!"
    print("[check] codes_to_ids / ids_to_codes round-trip: OK")

    recon = codec.decode(codes)
    out = r"A:\aimodel\samples\clip0_roundtrip.wav"
    codec.save_wav(out, recon)
    print(f"[out ] wrote {out}  ({len(recon)} samples)")
    print("Listen to clip0_roundtrip.wav — it should sound like the input (codec-degraded).")
