"""
The model's EARS: a frozen Whisper encoder that turns a waveform into a sequence
of embeddings the backbone can attend to.

    wav (any sr) --16k mono--> log-mel --Whisper encoder(frozen)--> [T, 512]

Whisper pads audio to 30 s, so the encoder always emits 1500 frames of 512-d.
Those get pooled + projected into the backbone's 896-d space by AudioInProjector
(see projectors.py). This is the symmetric twin of audio_codec.py (the mouth).

Frozen: no gradients. For training we cache these embeddings to disk once, then
train only the projector -- the 6 GB trick from OMNI_PLAN.md.
"""
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import WhisperModel, WhisperFeatureExtractor

WHISPER_ID = "openai/whisper-base"
WHISPER_SR = 16000
ENC_DIM = 512          # whisper-base d_model


def load_wav_16k(path):
    """Read a wav, mono, float32, resampled to Whisper's 16 kHz."""
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != WHISPER_SR:
        from math import gcd
        g = gcd(sr, WHISPER_SR)
        data = resample_poly(data, WHISPER_SR // g, sr // g)
    return data.astype(np.float32)


class AudioInEncoder:
    def __init__(self, device="cuda"):
        self.device = device
        self.fe = WhisperFeatureExtractor.from_pretrained(WHISPER_ID)
        # we only need the encoder half
        self.model = WhisperModel.from_pretrained(WHISPER_ID).encoder.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, wav):
        """float mono wav (any sr) -> FloatTensor [T, 512] frame embeddings."""
        if isinstance(wav, str):
            wav = load_wav_16k(wav)
        feats = self.fe(wav, sampling_rate=WHISPER_SR, return_tensors="pt")
        x = feats.input_features.to(self.device)          # [1, 80, 3000]
        out = self.model(x).last_hidden_state             # [1, 1500, 512]
        return out[0].float().cpu()


if __name__ == "__main__":
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = AudioInEncoder(device=dev)
    src = sys.argv[1] if len(sys.argv) > 1 else r"A:\aimodel\samples\clip0.wav"
    wav = load_wav_16k(src)
    print(f"[in ] {src}  {len(wav)} samples = {len(wav)/WHISPER_SR:.2f}s @ 16kHz")
    emb = enc.encode(wav)
    print(f"[emb] {tuple(emb.shape)}  (frames, dim)  dtype={emb.dtype}")
    print(f"[emb] mean={emb.mean():.3f} std={emb.std():.3f}  -> nonzero, encoder is alive")
