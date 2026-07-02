"""
Scale M2 (listening) from ONE overfit clip to the whole SAPI corpus, so the ears
GENERALIZE to speech they weren't trained on -- not just clip0.

Two phases (so it survives a saturated/hot GPU and TDR resets):

  1) cache   : run the frozen Whisper encoder ONCE over every clip, save the
               embeddings to disk. Light (encoder can run on CPU). Do this anytime.
  2) train   : load only the cached embeddings + backbone (Whisper not resident),
               train the audio-in projector with single-example SGD, resumable
               checkpoints. Held-out clips are never trained on -> honest ASR test.

Usage:
  python train_m2_corpus.py cache          # phase 1 (light; safe on a busy GPU)
  python train_m2_corpus.py train          # phase 2 (needs ~1.5 GB free; resumable)
  python train_m2_corpus.py eval           # transcribe the held-out clips
"""
import os, sys, glob, time, math, random
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch

CORPUS = r"A:\aimodel\corpus\train"
BACKBONE = r"A:\aimodel\distilled-student"
CACHE = r"A:\aimodel\corpus\whisper_cache.pt"
CKPT = r"A:\aimodel\audio_in_projector_corpus.pt"
STEPFILE = r"A:\aimodel\audio_in_projector_corpus.step"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = "Transcribe the speech.\nAudio: "
SEP = "\nTranscript: "
N_HELDOUT = 5            # last 5 clips are the generalization test set
LR = 3e-4
STEPS = 1200             # ~60 exposures/clip over 20 train clips
random.seed(0)


def pairs():
    """(wav, transcript) for every clip, sorted; last N_HELDOUT are held out."""
    out = []
    for wav in sorted(glob.glob(os.path.join(CORPUS, "*.wav"))):
        txt = os.path.splitext(wav)[0] + ".txt"
        if os.path.exists(txt):
            out.append((wav, open(txt, encoding="utf-8").read().strip()))
    return out


# ---------------- phase 1: cache Whisper embeddings ----------------------
def phase_cache():
    from audio_in_encoder import AudioInEncoder, load_wav_16k, WHISPER_SR
    # encoder can run on CPU to avoid a busy/hot GPU
    dev = "cpu" if (torch.cuda.is_available() and _gpu_busy()) else DEV
    print(f"[cache] encoding on {dev} (GPU busy -> CPU fallback)")
    enc = AudioInEncoder(device=dev)
    data = pairs()
    cache = {}
    for wav, tx in data:
        w = load_wav_16k(wav)
        n = min(1500, int(len(w) / WHISPER_SR / 30 * 1500) + 8)
        cache[wav] = {"emb": enc.encode(w)[:n].clone(), "text": tx}
        print(f"  {os.path.basename(wav):16s} {n:4d} frames  {tx!r}")
    torch.save(cache, CACHE)
    print(f"[cache] {len(cache)} clips -> {CACHE}")


def _gpu_busy():
    try:
        import subprocess
        u = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free",
             "--format=csv,noheader,nounits"]).decode().strip().splitlines()[0]
        util, free = [int(x) for x in u.split(",")]
        return util > 60 or free < 1800
    except Exception:
        return False


# ---------------- phase 2: train projector on cache ----------------------
def phase_train():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from projectors import AudioInProjector
    cache = torch.load(CACHE)
    data = pairs()
    train = [w for w, _ in data[:-N_HELDOUT]]
    print(f"[train] {len(train)} train clips, {N_HELDOUT} held out")

    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    emb_layer = model.get_input_embeddings()

    proj = AudioInProjector().to(DEV).float()
    start = 0
    if os.path.exists(CKPT):
        proj.load_state_dict(torch.load(CKPT))
        start = int(open(STEPFILE).read()) if os.path.exists(STEPFILE) else 0
        print(f"[resume] @ step {start}")
    opt = torch.optim.AdamW(proj.parameters(), lr=LR)

    def embed(text, first=False):
        ids = tok(text, return_tensors="pt", add_special_tokens=first).input_ids.to(DEV)
        return emb_layer(ids)[0], ids[0]
    pre, _ = embed(PROMPT, first=True)
    sep, _ = embed(SEP)

    order = []
    t0 = time.time()
    for step in range(start + 1, STEPS + 1):
        if not order:
            order = train[:]; random.shuffle(order)
        wav = order.pop()
        a = proj(cache[wav]["emb"].to(DEV)).half()
        tgt, tgt_ids = embed(cache[wav]["text"] + tok.eos_token)
        seq = torch.cat([pre, a, sep, tgt], 0)[None]
        n_ctx = pre.shape[0] + a.shape[0] + sep.shape[0]
        labels = torch.full((seq.shape[1],), -100, device=DEV, dtype=torch.long)
        labels[n_ctx:] = tgt_ids
        loss = model(inputs_embeds=seq, labels=labels[None]).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == start + 1:
            print(f"  step {step:4d}/{STEPS} | loss {loss.item():.4f} "
                  f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
            torch.save(proj.state_dict(), CKPT); open(STEPFILE, "w").write(str(step))
    torch.save(proj.state_dict(), CKPT); open(STEPFILE, "w").write(str(STEPS))
    print(f"[train] done in {time.time()-t0:.1f}s -> {CKPT}")


# ---------------- phase 3: eval on held-out clips ------------------------
@torch.no_grad()
def phase_eval():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from projectors import AudioInProjector
    cache = torch.load(CACHE)
    data = pairs()
    held = data[-N_HELDOUT:]
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForCausalLM.from_pretrained(BACKBONE, dtype=torch.float16).to(DEV).eval()
    proj = AudioInProjector().to(DEV).float()
    proj.load_state_dict(torch.load(CKPT)); proj.eval()
    emb_layer = model.get_input_embeddings()

    def embed(text, first=False):
        ids = tok(text, return_tensors="pt", add_special_tokens=first).input_ids.to(DEV)
        return emb_layer(ids)[0]
    pre = embed(PROMPT, first=True); sep = embed(SEP)

    print(f"[eval] {N_HELDOUT} HELD-OUT clips (never trained on):")
    exact = 0
    for wav, gold in held:
        a = proj(cache[wav]["emb"].to(DEV)).half()
        ctx = torch.cat([pre, a, sep], 0)[None]
        out = model.generate(inputs_embeds=ctx, max_new_tokens=24, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        hyp = tok.decode(out[0], skip_special_tokens=True).strip()
        ok = hyp.lower() == gold.lower(); exact += ok
        print(f"  {os.path.basename(wav):14s} gold={gold!r}\n                 hyp ={hyp!r}  {'EXACT' if ok else 'diff'}")
    print(f"\n[eval] {exact}/{N_HELDOUT} exact on held-out speech "
          f"(generalization, not memorization)")


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "cache"
    {"cache": phase_cache, "train": phase_train, "eval": phase_eval}[phase]()
