"""
M2 milestone: give the model EARS. Prove the voice->text wire end-to-end by
overfitting ONE clip -- freeze the backbone, train only the audio-in projector,
until the model transcribes the audio it hears.

Sequence fed to the backbone (as inputs_embeds):

  [ "Transcribe the speech.\nAudio: " ]  [ projected audio vectors ]  [ "\nTranscript: " ]  [ TARGET transcript ]
  |------------------ loss masked (-100) --------------------------------------------------|  |--- CE loss ---|

Only the projector (~2 M params) gets gradients. If the loss falls and the model
then transcribes the clip from audio alone, the "ears" wire works -- the symmetric
twin of the TTS "mouth" in train_tts.py.
"""
import os, time, math
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from audio_in_encoder import AudioInEncoder, load_wav_16k, WHISPER_SR
from projectors import AudioInProjector

BACKBONE = r"A:\aimodel\distilled-student"
CLIP = r"A:\aimodel\samples\clip0.wav"
TXT = r"A:\aimodel\samples\clip0.txt"
DEV = "cuda"
STEPS = 250
LR = 3e-4
PROMPT = "Transcribe the speech.\nAudio: "
SEP = "\nTranscript: "


def embed_text(model, tok, text, add_special=False):
    ids = tok(text, return_tensors="pt", add_special_tokens=add_special).input_ids.to(DEV)
    return model.get_input_embeddings()(ids)[0], ids[0]     # [n,896], [n]


def main():
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1) frozen ears: encode the clip once, trim to the active (non-padded) span
    enc = AudioInEncoder(device=DEV)
    wav = load_wav_16k(CLIP)
    dur = len(wav) / WHISPER_SR
    audio_emb = enc.encode(wav)                                  # [1500, 512]
    n_active = min(1500, int(dur / 30 * 1500) + 8)               # ~active frames
    audio_emb = audio_emb[:n_active].to(DEV)
    del enc; torch.cuda.empty_cache()
    with open(TXT, encoding="utf-8") as f:
        transcript = f.read().strip()
    print(f"[data] clip {dur:.2f}s -> {n_active} whisper frames "
          f"(-> {n_active//4} audio tokens) | target={transcript!r}")

    # 2) trainable bridge (fp32 for stable optimization)
    proj = AudioInProjector().to(DEV).float()
    opt = torch.optim.AdamW(proj.parameters(), lr=LR)
    n_params = sum(p.numel() for p in proj.parameters())
    print(f"[proj] AudioInProjector: {n_params/1e6:.2f} M trainable params")

    # static text pieces (frozen backbone embeddings)
    pre_emb, _ = embed_text(model, tok, PROMPT, add_special=True)
    sep_emb, _ = embed_text(model, tok, SEP)
    tgt_emb, tgt_ids = embed_text(model, tok, transcript + tok.eos_token)

    def build_seq():
        a = proj(audio_emb).half()                               # [T/4, 896]
        seq = torch.cat([pre_emb, a, sep_emb, tgt_emb], dim=0)[None]   # [1, L, 896]
        n_ctx = pre_emb.shape[0] + a.shape[0] + sep_emb.shape[0]
        labels = torch.full((seq.shape[1],), -100, device=DEV, dtype=torch.long)
        labels[n_ctx:] = tgt_ids                                 # loss only on transcript
        return seq, labels[None], n_ctx

    print(f"\n[before] {transcribe(model, tok, proj, audio_emb, pre_emb, sep_emb)!r}")

    print(f"\n[train] overfit 1 clip, {STEPS} steps, projector-only")
    t0 = time.time()
    for step in range(1, STEPS + 1):
        seq, labels, _ = build_seq()
        out = model(inputs_embeds=seq, labels=labels)
        opt.zero_grad(); out.loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == 1:
            print(f"  step {step:3d} | loss {out.loss.item():.4f} "
                  f"| ppl {math.exp(min(out.loss.item(),20)):7.2f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    print(f"[train] done in {time.time()-t0:.1f}s")

    print(f"\n[after]  {transcribe(model, tok, proj, audio_emb, pre_emb, sep_emb)!r}")
    torch.save(proj.state_dict(), r"A:\aimodel\audio_in_projector.pt")
    print("[save] audio_in_projector.pt")


@torch.no_grad()
def transcribe(model, tok, proj, audio_emb, pre_emb, sep_emb):
    a = proj(audio_emb).half()
    ctx = torch.cat([pre_emb, a, sep_emb], dim=0)[None]          # [1, n_ctx, 896]
    out = model.generate(inputs_embeds=ctx, max_new_tokens=32, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True).strip()


if __name__ == "__main__":
    main()
