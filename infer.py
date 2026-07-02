"""
Local LLM inference on a 4-6GB VRAM GPU.

Model: Qwen/Qwen2.5-1.5B-Instruct  (fp16, ~3.1 GB VRAM)
Downloads to A:\\aimodel\\models on first run, then loads from disk.

Usage:
    python infer.py                       # runs a built-in demo prompt
    python infer.py "your prompt here"    # single prompt
    python infer.py --chat                # interactive chat loop
"""
import os
import sys
import time

# Keep all model/cache files local to this project.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(PROJECT_DIR, "models"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[load] device={device} dtype={dtype} model={MODEL_ID}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()
    print(f"[load] ready in {time.time() - t0:.1f}s")
    if device == "cuda":
        used = torch.cuda.memory_allocated() / 1e9
        print(f"[load] VRAM allocated: {used:.2f} GB")
    return tok, model, device


def generate(tok, model, device, user_msg, system="You are a helpful assistant."):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            repetition_penalty=1.05,
        )
    gen = out[0][inputs.input_ids.shape[1]:]
    reply = tok.decode(gen, skip_special_tokens=True)
    dt = time.time() - t0
    n = gen.shape[0]
    print(f"[gen] {n} tokens in {dt:.1f}s ({n / dt:.1f} tok/s)")
    return reply


def main():
    args = [a for a in sys.argv[1:]]
    chat_mode = "--chat" in args
    args = [a for a in args if a != "--chat"]

    tok, model, device = load()

    if chat_mode:
        print("\n[chat] type 'exit' to quit\n")
        while True:
            try:
                q = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if not q:
                continue
            print("bot>", generate(tok, model, device, q), "\n")
        return

    prompt = " ".join(args) if args else "In two sentences, explain what a GPU is."
    print(f"\n>>> {prompt}\n")
    print(generate(tok, model, device, prompt))


if __name__ == "__main__":
    main()
