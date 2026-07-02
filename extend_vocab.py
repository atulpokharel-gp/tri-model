"""
Give the language model a mouth: extend its vocabulary with audio tokens.

Original Qwen2-0.5B vocab = 151936 text tokens. We append, IN ORDER:

    id 151936 .. 152959  ->  2 codebooks x 1024 audio-code tokens  (<aud_cb_code>)
    id 152960            ->  <audio_start>
    id 152961            ->  <audio_end>

so that audio code (cb, code) == AUDIO_BASE + cb*1024 + code  (matches audio_codec.py).
The new embedding rows are random-initialised — they produce static until trained.
Because config has tie_word_embeddings=true, one resize covers input & output.
"""
import os, sys
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from audio_codec import AUDIO_BASE, N_CODEBOOKS, CODEBOOK_SIZE

SRC = r"A:\aimodel\distilled-student"
DST = sys.argv[1] if len(sys.argv) > 1 else r"A:\aimodel\tts-student"
AUDIO_START = "<audio_start>"
AUDIO_END = "<audio_end>"


def main():
    tok = AutoTokenizer.from_pretrained(SRC)
    model = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.bfloat16)
    # NOTE: tokenizer has fewer tokens (151665) than the padded embedding matrix
    # (config vocab_size 151936). The audio base is the *tokenizer* length — that
    # is where add_tokens() will place the first new id. Persist it to config so
    # data/inference use the true value instead of a hardcoded guess.
    base = len(tok)
    print(f"[vocab] tokenizer base = {base}  (embedding rows = "
          f"{model.get_input_embeddings().weight.shape[0]})")

    # order matters: index offset must equal cb*CODEBOOK_SIZE + code
    audio_toks = [f"<aud_{cb}_{code}>"
                  for cb in range(N_CODEBOOKS)
                  for code in range(CODEBOOK_SIZE)]
    new_toks = audio_toks + [AUDIO_START, AUDIO_END]
    added = tok.add_tokens(new_toks, special_tokens=True)
    print(f"[vocab] {base} -> {len(tok)}  (+{added} tokens)")

    # sanity: ids landed exactly where the flat-id layout expects
    assert tok.convert_tokens_to_ids("<aud_0_0>") == base
    assert tok.convert_tokens_to_ids("<aud_1_0>") == base + CODEBOOK_SIZE
    assert tok.convert_tokens_to_ids(AUDIO_START) == base + N_CODEBOOKS * CODEBOOK_SIZE
    assert tok.convert_tokens_to_ids(AUDIO_END) == base + N_CODEBOOKS * CODEBOOK_SIZE + 1
    print("[vocab] audio id layout verified")

    old_rows = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tok))
    new_rows = model.get_input_embeddings().weight.shape[0]
    print(f"[embed] rows {old_rows} -> {new_rows} (tied={model.config.tie_word_embeddings})")

    # seed new rows near the mean of existing embeddings (gentler than pure random)
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        mean = emb[:base].mean(0, keepdim=True)
        std = emb[:base].std().item()
        emb[base:] = mean + torch.randn_like(emb[base:]) * std * 0.1

    model.config.audio_base_id = base
    model.config.audio_start_id = tok.convert_tokens_to_ids(AUDIO_START)
    model.config.audio_end_id = tok.convert_tokens_to_ids(AUDIO_END)
    model.save_pretrained(DST)
    tok.save_pretrained(DST)
    print(f"[save] {DST}")


if __name__ == "__main__":
    main()
