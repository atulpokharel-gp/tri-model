"""
Self-improvement loop (STaR / ReST style) on the distilled student.

The idea you described, made real and measurable:
  * "multi-student / different perceptions"  -> sample many diverse solutions
                                                (different personas + temperature)
  * "teacher gets new knowledge"             -> a VERIFIER keeps only CORRECT solutions
                                                (this is the key that prevents collapse)
  * "self-improving, smarter"                -> fine-tune the model on its own verified
                                                correct reasoning, then re-measure accuracy

Task: 2-digit x 2-digit multiplication with step-by-step reasoning.
Checkable ground truth -> we can OBJECTIVELY measure whether the model got smarter.
"""
import os, re, time, random
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")
random.seed(0)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import bitsandbytes as bnb

MODEL = r"A:\aimodel\distilled-student"
DEV = "cuda"

# "different perceptions": diverse system prompts = diverse students
PERSONAS = [
    "You are careful. Solve the multiplication step by step, then give the final answer.",
    "You are a math tutor. Break the product into tens and ones, add the partial products.",
    "You compute digit by digit and double-check before answering.",
]
ANSWER_RULE = " End with the final answer on its own line as '#### <number>'."

N_TRAIN, N_TEST = 24, 30      # problems
K = 6                          # candidate solutions per problem ("multi-student")
GEN_TOK = 200
ROUNDS = 2


def make_problems(n):
    probs = []
    while len(probs) < n:
        a, b = random.randint(11, 99), random.randint(11, 99)
        probs.append((a, b, a * b))
    return probs


def build_prompt(tok, a, b, persona):
    msg = [{"role": "system", "content": persona + ANSWER_RULE},
           {"role": "user", "content": f"What is {a} x {b}?"}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def parse_answer(text):
    m = re.findall(r"####\s*(-?\d+)", text)
    if m:
        return int(m[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


@torch.no_grad()
def generate(model, tok, prompts, k=1, sample=False, temp=0.9):
    model.eval()
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
    t0 = time.time()
    out = model.generate(
        **enc, max_new_tokens=GEN_TOK,
        do_sample=sample, temperature=temp if sample else None,
        top_p=0.95 if sample else None, num_return_sequences=k,
        pad_token_id=tok.pad_token_id,
    )
    dt = time.time() - t0
    gen = out[:, enc.input_ids.shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=True)
    ntok = gen.shape[0] * gen.shape[1]
    return texts, ntok / dt


def evaluate(model, tok, problems):
    correct, speeds = 0, []
    for i in range(0, len(problems), 6):          # eval in mini-batches
        batch = problems[i:i + 6]
        prompts = [build_prompt(tok, a, b, PERSONAS[0]) for a, b, _ in batch]
        texts, tps = generate(model, tok, prompts, k=1, sample=False)
        speeds.append(tps)
        for (a, b, gold), txt in zip(batch, texts):
            if parse_answer(txt) == gold:
                correct += 1
    return correct / len(problems), sum(speeds) / len(speeds)


def gather_verified(model, tok, problems):
    """Multi-student generation + verification -> correct (prompt, solution) pairs."""
    dataset, n_gen, n_keep = [], 0, 0
    for a, b, gold in problems:
        prompts = [build_prompt(tok, a, b, PERSONAS[j % len(PERSONAS)]) for j in range(K)]
        texts, _ = generate(model, tok, prompts, k=1, sample=True, temp=0.9)
        n_gen += len(texts)
        kept_this = None
        for p, txt in zip(prompts, texts):
            if parse_answer(txt) == gold:          # VERIFIER = ground truth
                kept_this = (p, txt.strip())
                break                               # keep one correct trace per problem
        if kept_this:
            dataset.append(kept_this)
            n_keep += 1
    return dataset, n_gen, n_keep


def finetune(model, tok, dataset, epochs=2, lr=1e-5):
    model.train()
    model.config.use_cache = False
    opt = bnb.optim.Adam8bit(model.parameters(), lr=lr)
    order = list(range(len(dataset)))
    for ep in range(epochs):
        random.shuffle(order)
        tot = 0.0
        for idx in order:
            prompt, sol = dataset[idx]
            p_ids = tok(prompt, return_tensors="pt").input_ids
            s_ids = tok(sol + tok.eos_token, return_tensors="pt").input_ids
            ids = torch.cat([p_ids, s_ids], 1)[:, :512].to(DEV)
            logits = model(ids).logits[:, :-1].float().squeeze(0)
            targets = ids[:, 1:].squeeze(0)
            mask = torch.zeros_like(targets, dtype=torch.bool)
            mask[p_ids.shape[1] - 1:] = True        # loss only on the solution
            loss = F.cross_entropy(logits[mask], targets[mask])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        print(f"    epoch {ep+1}: loss {tot/len(dataset):.3f}")
    model.config.use_cache = True


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(DEV)

    test = make_problems(N_TEST)
    train = make_problems(N_TRAIN)

    acc, tps = evaluate(model, tok, test)
    print(f"\n[round 0 / baseline]  accuracy = {acc*100:.1f}%   gen speed = {tps:.1f} tok/s")

    for r in range(1, ROUNDS + 1):
        print(f"\n--- self-improvement round {r} ---")
        t0 = time.time()
        data, n_gen, n_keep = gather_verified(model, tok, train)
        print(f"  multi-student: generated {n_gen} solutions, "
              f"verifier kept {n_keep} correct ({100*n_keep/n_gen:.0f}%)  "
              f"[{time.time()-t0:.0f}s]")
        if not data:
            print("  no correct solutions to learn from this round; stopping.")
            break
        print(f"  teach-back: fine-tuning on {len(data)} verified traces")
        finetune(model, tok, data)
        acc, tps = evaluate(model, tok, test)
        print(f"[round {r}]  accuracy = {acc*100:.1f}%   gen speed = {tps:.1f} tok/s")

    model.save_pretrained(r"A:\aimodel\self-improved-student")
    tok.save_pretrained(r"A:\aimodel\self-improved-student")
    print("\n[save] -> A:\\aimodel\\self-improved-student")


if __name__ == "__main__":
    main()
