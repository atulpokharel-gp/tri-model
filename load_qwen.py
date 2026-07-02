"""
Load Qwen2.5-1.5B-Instruct in either normal (32K) or long-context (YaRN) mode.

    from load_qwen import load
    model, tok = load()                 # default: pristine 32K, fastest, best quality
    model, tok = load(long_context=True) # YaRN-scaled to 128K, opt-in

Why opt-in: static YaRN rescales ALL positions, which slightly degrades quality on
short/normal prompts. So keep the default for everyday use and only enable long_context
when you actually feed a very long document. Same weights are used either way -- no
duplication -- because rope_scaling is injected at load time, not baked into the cache.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _patch_gqa_for_pre_ampere():
    """On pre-Ampere GPUs (compute capability < 8.0, e.g. Turing RTX 20xx), SDPA's
    memory-efficient kernel does not support enable_gqa=True and aborts with
    'No available kernel', silently falling back to the math kernel -- which
    materializes the full seq x seq score matrix and OOMs on long prefills.
    Forcing repeat_kv (expand KV heads) lets the mem-efficient kernel engage,
    cutting the attention memory spike from GBs to ~hundreds of MB."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8:
        return
    import transformers.integrations.sdpa_attention as S
    if getattr(S, "_gqa_patched", False):
        return
    S.use_gqa_in_sdpa = lambda attention_mask, key: False
    S._gqa_patched = True

MODEL_PATH = (
    r"a:/aimodel/models/hub/models--Qwen--Qwen2.5-1.5B-Instruct"
    r"/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

# 32768 * factor = usable context. 4.0 -> 128K (Qwen-validated). Higher works but
# quality falls off fast on a 1.5B model trained at 32K.
YARN = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 32768,
    "rope_theta": 1000000.0,  # must be inside the dict for transformers 5.x YaRN init
}


def load(long_context=False, factor=4.0, quant_4bit=False, dtype=torch.float16, device="cuda"):
    """quant_4bit=True loads weights in 4-bit NF4 (~3GB -> ~1GB), freeing VRAM for a
    bigger KV cache. Combine with the quantized KV cache in generate() (see smoke_test.py)
    to push usable context far past the fp16 ceiling on small GPUs."""
    _patch_gqa_for_pre_ampere()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    # SDPA uses a memory-efficient/flash attention kernel instead of materializing the
    # full seq x seq score matrix -- essential to avoid OOM spikes during long prefills.
    # dtype MUST be float16 on Turing (sm_75): its mem-efficient kernel rejects bfloat16
    # (Ampere+ only) and silently falls back to the memory-hungry math kernel.
    kwargs = dict(device_map=device, attn_implementation="sdpa", dtype=dtype)
    if quant_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    if long_context:
        kwargs["rope_scaling"] = {**YARN, "factor": float(factor)}
        kwargs["max_position_embeddings"] = int(32768 * factor)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **kwargs)
    return model, tok


def make_quant_kv(model, nbits=8):
    """Build a fresh HQQ-quantized KV cache to pass as generate(past_key_values=...).
    A new cache is required per generation call. We construct it directly rather than
    via generate(cache_implementation=...) because that path drops the backend and
    silently falls back to the quanto backend.

    nbits=8 is the default: on a 1.5B model with 2 KV heads, 4-bit destroys retrieval
    quality (needle test fails) while saving almost no memory over 8-bit, since the KV
    cache is small relative to activations. 8-bit retrieves correctly and still undercuts
    fp16 memory. Drop to 4 only if you measure a real memory need and accept the quality
    hit; raise nothing higher (HQQ KV supports 1/2/3/4/8)."""
    from transformers.cache_utils import QuantizedCache
    return QuantizedCache(backend="hqq", config=model.config, nbits=nbits,
                          q_group_size=32, residual_length=64)


@torch.no_grad()
def chunked_generate(model, input_ids, max_new_tokens=128, chunk=4096, nbits=8, greedy=True):
    """Long-context generation that fits huge prompts on a small GPU.

    Feeds the prompt through the model in `chunk`-sized windows so activation memory
    stays bounded by the chunk size, not the full prompt length, while an 8-bit HQQ
    KV cache accumulates on-GPU. Two things make the prefill cheap:
      * logits_to_keep=1 -- skip the [chunk x 152K-vocab] logits tensor (~1.2GB/chunk)
        for every window except where we need the next-token distribution.
      * the mem-efficient SDPA kernel (see load()/_patch_gqa) keeps attention O(chunk),
        not O(chunk x context).
    For best results run under PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to
    avoid fragmentation near the VRAM ceiling.

    Returns the generated token ids (prompt excluded). Greedy decoding by default.
    """
    kv = make_quant_kv(model, nbits=nbits)
    n = input_ids.shape[1]
    for i in range(0, n, chunk):
        out = model(input_ids=input_ids[:, i:i + chunk], past_key_values=kv,
                    use_cache=True, logits_to_keep=1)
        kv = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    gen = [nxt]
    for _ in range(max_new_tokens - 1):
        out = model(input_ids=nxt, past_key_values=kv, use_cache=True, logits_to_keep=1)
        kv = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        if nxt.item() in (model.config.eos_token_id if isinstance(model.config.eos_token_id, (list, tuple))
                          else [model.config.eos_token_id]):
            break
        gen.append(nxt)
    return torch.cat(gen, dim=1)


if __name__ == "__main__":
    for lc in (False, True):
        model, tok = load(long_context=lc)
        print(f"long_context={lc}: max_pos={model.config.max_position_embeddings}, "
              f"rope_scaling={getattr(model.config, 'rope_scaling', None)}")
        del model
        torch.cuda.empty_cache()
