"""
OMNI inference: one loop, one backbone, any mix of modalities in -> text out
(+ optional voice out). Consolidates the proven wires:

    M2 ears  : audio -> Whisper enc(❄) -> AudioInProjector -> backbone
    M3/M4 eyes: image -> SigLIP(❄)     -> VisionProjector  -> backbone
    M1 mouth : backbone text -> (TTS student) -> EnCodec -> waveform

You describe a request as an ordered list of segments, e.g.
    [("text","Transcribe the speech.\nAudio: "), ("audio", clip),
     ("text","\nTranscript: ")]
Each segment becomes embeddings in ONE sequence; the frozen backbone reasons over
all of them and generates text. This is the machinery behind the "I want to go to
Nepal" loop: voice in -> understand -> reason -> reply (text or voice).

NOTE: the projectors here are the single-example overfits from M2/M4, so the ears
generalize only to clip0 and the eyes to the two shapes. The pipeline is general;
the *coverage* is only as wide as the (toy) training data. Scaling = more data,
same loop.
"""
import os
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BACKBONE = r"A:\aimodel\distilled-student"
AUDIO_PROJ = r"A:\aimodel\audio_in_projector.pt"
VISION_PROJ = r"A:\aimodel\vision_projector_vqa.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class OmniModel:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(BACKBONE)
        self.model = AutoModelForCausalLM.from_pretrained(
            BACKBONE, dtype=torch.float16).to(DEV).eval()
        self._audio_enc = self._vision_enc = None
        self._audio_proj = self._vision_proj = None

    # ---- lazy modality encoders/projectors (loaded on first use) ----------
    def _ensure_audio(self):
        if self._audio_proj is None:
            from audio_in_encoder import AudioInEncoder
            from projectors import AudioInProjector
            self._audio_enc = AudioInEncoder(device=DEV)
            self._audio_proj = AudioInProjector().to(DEV).float()
            self._audio_proj.load_state_dict(torch.load(AUDIO_PROJ)); self._audio_proj.eval()

    def _ensure_vision(self):
        if self._vision_proj is None:
            from vision_encoder import VisionEncoder
            from projectors import VisionProjector
            self._vision_enc = VisionEncoder(device=DEV)
            self._vision_proj = VisionProjector().to(DEV).float()
            self._vision_proj.load_state_dict(torch.load(VISION_PROJ)); self._vision_proj.eval()

    # ---- segment -> embeddings -------------------------------------------
    @torch.no_grad()
    def _embed(self, kind, value, first=False):
        if kind == "text":
            ids = self.tok(value, return_tensors="pt",
                           add_special_tokens=first).input_ids.to(DEV)
            return self.model.get_input_embeddings()(ids)[0]
        if kind == "audio":
            self._ensure_audio()
            from audio_in_encoder import load_wav_16k, WHISPER_SR
            wav = load_wav_16k(value)
            emb = self._audio_enc.encode(wav)
            n = min(1500, int(len(wav) / WHISPER_SR / 30 * 1500) + 8)   # active span
            return self._audio_proj(emb[:n].to(DEV)).half()
        if kind == "image":
            self._ensure_vision()
            return self._vision_proj(self._vision_enc.encode(value).to(DEV)).half()
        raise ValueError(kind)

    @torch.no_grad()
    def generate(self, segments, max_new_tokens=48):
        embs = [self._embed(k, v, first=(i == 0)) for i, (k, v) in enumerate(segments)]
        seq = torch.cat(embs, dim=0)[None]
        out = self.model.generate(inputs_embeds=seq, max_new_tokens=max_new_tokens,
                                  do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    # ---- convenience paths ------------------------------------------------
    def transcribe(self, audio_path):
        return self.generate([("text", "Transcribe the speech.\nAudio: "),
                              ("audio", audio_path), ("text", "\nTranscript: ")], 32)

    def ask_image(self, image_path, question):
        return self.generate([("text", "Look and answer.\nImage: "),
                              ("image", image_path),
                              ("text", f"\nQ: {question}\nA: ")], 6)

    def respond_text(self, user_text):
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True)
        return self.generate([("text", prompt)], 64)


def demo():
    clip = r"A:\aimodel\samples\clip0.wav"
    omni = OmniModel()
    print("=" * 64)
    print("OMNI capstone — voice in -> understand -> reason -> reply")
    print("=" * 64)

    # 1) LISTEN: spoken audio -> text (M2 ears, one model)
    heard = omni.transcribe(clip)
    print(f"\n[1 LISTEN] (spoken clip0) -> heard: {heard!r}")

    # 2) REASON: the same backbone responds to what it heard
    reply = omni.respond_text(f"I heard someone say: '{heard}'. Reply in one short sentence.")
    print(f"[2 REASON] -> reply: {reply!r}")

    # 3) SEE (bonus): the same loop answers about an image
    ans = omni.ask_image(r"A:\aimodel\samples\img1.png", "What color is the shape?")
    print(f"[3 SEE   ] (blue square) 'What color?' -> {ans!r}")

    print("\nOne backbone, three modalities, one inference loop. "
          "Voice-out (mouth) is wired via tts_infer.py -- see notes.")


if __name__ == "__main__":
    demo()
