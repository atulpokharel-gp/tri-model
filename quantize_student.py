"""
4-bit quantize the distilled student and benchmark size / VRAM / speed.
Saves an NF4-quantized copy to disk and reloads it to prove it runs.
"""
import os, time, glob
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SRC = r"A:\aimodel\distilled-student"
DST = r"A:\aimodel\distilled-student-4bit"
DEV = "cuda"


def dir_mb(path):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "*.safetensors"))) / 1e6


def bench(model, tok, label):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    text = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a neural network is in 3 sentences."}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    # warmup
    model.generate(ids, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    dt = time.time() - t0
    n = out.shape[1] - ids.shape[1]
    vram = torch.cuda.max_memory_allocated() / 1e9
    reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"\n=== {label} ===")
    print(f"  VRAM (weights+activations): {vram:.2f} GB")
    print(f"  speed: {n} tok in {dt:.1f}s = {n/dt:.1f} tok/s")
    print(f"  sample: {reply[:160]!r}")
    return vram, n / dt


def main():
    tok = AutoTokenizer.from_pretrained(SRC)

    # 1) baseline: distilled student in bf16
    print("[1/3] loading distilled student (bf16)...")
    m_bf16 = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.bfloat16).to(DEV)
    m_bf16.eval()
    v_bf16, s_bf16 = bench(m_bf16, tok, "distilled student — bf16")
    del m_bf16
    torch.cuda.empty_cache()

    # 2) quantize to 4-bit NF4 and SAVE to disk
    print("\n[2/3] quantizing to 4-bit (NF4) and saving...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    m_4bit = AutoModelForCausalLM.from_pretrained(SRC, quantization_config=bnb_cfg, device_map=DEV)
    m_4bit.save_pretrained(DST)
    tok.save_pretrained(DST)

    # 3) reload the saved 4-bit model from disk and benchmark
    del m_4bit
    torch.cuda.empty_cache()
    print("[3/3] reloading saved 4-bit model from disk...")
    m_reload = AutoModelForCausalLM.from_pretrained(DST, device_map=DEV)
    m_reload.eval()
    v_4bit, s_4bit = bench(m_reload, tok, "distilled student — 4-bit NF4 (reloaded from disk)")

    # summary
    d_bf16, d_4bit = dir_mb(SRC), dir_mb(DST)
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'variant':28s} {'disk MB':>9s} {'VRAM GB':>9s} {'tok/s':>7s}")
    print(f"{'distilled student bf16':28s} {d_bf16:9.0f} {v_bf16:9.2f} {s_bf16:7.1f}")
    print(f"{'distilled student 4-bit':28s} {d_4bit:9.0f} {v_4bit:9.2f} {s_4bit:7.1f}")
    print(f"\ndisk: {d_bf16/d_4bit:.1f}x smaller   |   VRAM: {v_bf16/v_4bit:.1f}x smaller")


if __name__ == "__main__":
    main()
