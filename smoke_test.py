"""
Long-context smoke test for Qwen2.5-1.5B-Instruct with YaRN.

For each target length it builds a prompt of ~N tokens: filler text with a secret
passphrase hidden near the start, then asks the model to recall it (needle-in-a-haystack).
It checks the answer contains the needle (coherence + retrieval) and records peak VRAM.
On CUDA OOM it stops and reports the largest length that worked.

    python smoke_test.py                # default ladder up to 128K
    python smoke_test.py 4000 8000 16000
"""
import sys, gc, torch
from load_qwen import load, make_quant_kv

NEEDLE = "The vault passphrase is ORANGE-42-FALCON."
FILLER = ("The quick brown fox jumps over the lazy dog near the old stone bridge. ")


def build_prompt(tok, target_tokens):
    # Needle sits ~10% into the context; pad with filler to hit the token target.
    filler_ids = tok(FILLER, add_special_tokens=False)["input_ids"]
    reps = max(1, target_tokens // len(filler_ids))
    body = FILLER * reps
    cut = len(body) // 10
    doc = body[:cut] + " " + NEEDLE + " " + body[cut:]
    msg = [{"role": "user",
            "content": f"{doc}\n\nQuestion: What is the vault passphrase? Answer with just the passphrase."}]
    return tok.apply_chat_template(msg, add_generation_prompt=True,
                                   return_tensors="pt", return_dict=True)


def run(lengths, quant=True):
    model, tok = load(long_context=True, quant_4bit=quant)
    mode = "4-bit weights + 8-bit KV cache" if quant else "fp16 weights + fp16 KV cache"
    print(f"loaded: max_pos={model.config.max_position_embeddings}  [{mode}]\n")
    print(f"{'target':>8} {'actual_tok':>10} {'found':>6} {'peak_VRAM_GB':>12}   answer")
    best = 0
    for target in lengths:
        try:
            torch.cuda.reset_peak_memory_stats()
            inputs = build_prompt(tok, target).to("cuda")
            ids = inputs["input_ids"]
            n = ids.shape[1]
            kv = make_quant_kv(model) if quant else None
            # Pass input_ids only (no all-ones attention_mask) so transformers keeps the
            # mask None and SDPA takes the is_causal mem-efficient fast path.
            out = model.generate(input_ids=ids, max_new_tokens=24, do_sample=False, past_key_values=kv)
            ans = tok.decode(out[0][n:], skip_special_tokens=True).strip().replace("\n", " ")
            found = "ORANGE-42-FALCON" in ans.upper()
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"{target:>8} {n:>10} {str(found):>6} {peak:>12.2f}   {ans[:50]}")
            if found:
                best = n
            del out, inputs
            gc.collect(); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"{target:>8} {'--':>10} {'OOM':>6}  -> VRAM cap reached")
            gc.collect(); torch.cuda.empty_cache()
            break
    print(f"\nLargest context that retrieved the needle: {best} tokens")


if __name__ == "__main__":
    # Usage: python smoke_test.py [--fp16] [len1 len2 ...]
    args = sys.argv[1:]
    quant = True
    if "--fp16" in args:
        quant = False
        args.remove("--fp16")
    ladder = [int(x) for x in args] if args else [2000, 4000, 8000, 16000, 32000, 64000, 100000, 131000]
    run(ladder, quant=quant)
