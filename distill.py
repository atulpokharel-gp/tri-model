"""
Knowledge distillation: Qwen2.5-1.5B-Instruct (teacher) -> Qwen2.5-0.5B-Instruct (student).

White-box LOGIT distillation. Same tokenizer/vocab, so the student is trained to
match the teacher's full soft probability distribution (KL divergence) plus a
small cross-entropy term on the real tokens.

Fits ~6 GB VRAM: teacher in 4-bit (inference only), student in bf16 with 8-bit Adam
+ gradient checkpointing, batch=1, short sequences.
"""
import os, time
os.environ.setdefault("HF_HOME", r"A:\aimodel\models")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import bitsandbytes as bnb

TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda"

# --- distillation hyperparameters
T = 2.0          # temperature: softens distributions to expose "dark knowledge"
ALPHA = 0.9      # weight on KD (KL) loss; (1-ALPHA) on hard cross-entropy
LR = 1e-5
EPOCHS = 3
MAX_LEN = 192

# --- tiny demo corpus (instruction -> answer). Swap in a real dataset to scale up.
CORPUS = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Explain gravity in one sentence.",
     "Gravity is the force by which every mass attracts every other mass toward it."),
    ("Write a haiku about the ocean.",
     "Endless blue expanse\nWaves whisper ancient secrets\nHorizon calls home"),
    ("What is 12 times 8?", "12 times 8 equals 96."),
    ("Give one tip for better sleep.",
     "Keep a consistent sleep schedule by going to bed and waking up at the same time daily."),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
    ("Convert 100 Fahrenheit to Celsius.",
     "100 degrees Fahrenheit is approximately 37.8 degrees Celsius."),
    ("Name three primary colors.", "The three primary colors are red, blue, and yellow."),
    ("What language runs in the browser?", "JavaScript is the language that runs in web browsers."),
    ("Define photosynthesis briefly.",
     "Photosynthesis is how plants convert sunlight, water, and carbon dioxide into glucose and oxygen."),
]


def load_models(tok):
    print("[load] teacher (4-bit)...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER, quantization_config=bnb_cfg, device_map=DEV)
    teacher.eval()

    print("[load] student (bf16, trainable)...")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).to(DEV)
    student.config.use_cache = False
    student.gradient_checkpointing_enable()
    student.train()
    print(f"[load] VRAM after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    return teacher, student


def make_example(tok, instruction, answer):
    # Full chat-formatted sequence: prompt + assistant answer.
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, return_tensors="pt").input_ids
    a_ids = tok(answer + tok.eos_token, return_tensors="pt").input_ids
    ids = torch.cat([p_ids, a_ids], dim=1)[:, :MAX_LEN]
    # only train (compute loss) on the assistant-answer tokens
    loss_mask = torch.zeros_like(ids)
    loss_mask[:, p_ids.shape[1]:] = 1
    return ids.to(DEV), loss_mask.to(DEV)


def distill_step(teacher, student, ids, loss_mask):
    # teacher targets (no grad)
    with torch.no_grad():
        t_logits = teacher(ids).logits.float()
    s_logits = student(ids).logits.float()

    # predict token i+1 from position i -> shift
    s_logits = s_logits[:, :-1, :]
    t_logits = t_logits[:, :-1, :]
    targets = ids[:, 1:]
    mask = loss_mask[:, 1:].bool().squeeze(0)  # [seq-1]

    s_logits = s_logits.squeeze(0)[mask]       # [n, vocab]
    t_logits = t_logits.squeeze(0)[mask]
    targets = targets.squeeze(0)[mask]

    # KD loss: KL(teacher || student) with temperature, scaled by T^2
    kd = F.kl_div(
        F.log_softmax(s_logits / T, dim=-1),
        F.softmax(t_logits / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)
    # hard cross-entropy on the real next tokens
    ce = F.cross_entropy(s_logits, targets)
    loss = ALPHA * kd + (1 - ALPHA) * ce
    return loss, kd.item(), ce.item()


@torch.no_grad()
def sample(tok, model, instruction):
    was_training = model.training
    model.eval()
    text = tok.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    out = model.generate(ids, max_new_tokens=40, do_sample=False)
    if was_training:
        model.train()
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def main():
    tok = AutoTokenizer.from_pretrained(TEACHER)
    teacher, student = load_models(tok)

    probe = "What is the capital of France?"
    print(f"\n[before] student> {sample(tok, student, probe)!r}")

    opt = bnb.optim.Adam8bit(student.parameters(), lr=LR)
    print(f"\n[train] {EPOCHS} epochs x {len(CORPUS)} examples")
    step = 0
    t0 = time.time()
    for ep in range(EPOCHS):
        for instr, ans in CORPUS:
            ids, mask = make_example(tok, instr, ans)
            loss, kd, ce = distill_step(teacher, student, ids, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 5 == 0 or step == 1:
                print(f"  step {step:3d} | loss {loss.item():.3f} "
                      f"| KL {kd:.3f} | CE {ce:.3f} "
                      f"| VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"[train] done in {time.time()-t0:.1f}s")

    print(f"\n[after]  student> {sample(tok, student, probe)!r}")

    out_dir = r"A:\aimodel\distilled-student"
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"\n[save] distilled student -> {out_dir}")


if __name__ == "__main__":
    main()
