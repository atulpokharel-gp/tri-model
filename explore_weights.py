"""
Peek inside model.safetensors: what tensors exist, their shapes, dtypes, sizes.
"""
import os, glob, json, struct
from collections import defaultdict

SNAP = glob.glob(r"A:\aimodel\models\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\*")[0]
PATH = os.path.join(SNAP, "model.safetensors")

# --- safetensors format: [8-byte little-endian header length][JSON header][raw tensor bytes]
with open(PATH, "rb") as f:
    (hdr_len,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hdr_len))

meta = header.pop("__metadata__", {})
print(f"file: {PATH}")
print(f"header bytes: {hdr_len}  |  metadata: {meta}")
print(f"number of tensors: {len(header)}\n")

DT_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "F8_E4M3": 1, "I32": 4, "I64": 8}

# --- show a few representative tensors in full detail
print("=== sample tensors (name | dtype | shape | MB) ===")
for name in list(header)[:6]:
    t = header[name]
    lo, hi = t["data_offsets"]
    print(f"{name:45s} {t['dtype']:5s} {str(t['shape']):18s} {(hi-lo)/1e6:8.2f} MB")
print("  ... (one attention + MLP block shown; pattern repeats per layer)\n")

# --- group by role to see where the bytes go
groups = defaultdict(lambda: [0, 0])  # bytes, count
def role(n):
    if "embed" in n or "lm_head" in n: return "token embedding / output head"
    if "self_attn.q_proj" in n: return "attention: q_proj"
    if "self_attn.k_proj" in n: return "attention: k_proj"
    if "self_attn.v_proj" in n: return "attention: v_proj"
    if "self_attn.o_proj" in n: return "attention: o_proj"
    if "mlp.gate_proj" in n: return "mlp: gate_proj"
    if "mlp.up_proj"   in n: return "mlp: up_proj"
    if "mlp.down_proj" in n: return "mlp: down_proj"
    if "norm" in n: return "layernorms (rmsnorm)"
    return "other"

total_bytes = 0
total_params = 0
for name, t in header.items():
    lo, hi = t["data_offsets"]
    nbytes = hi - lo
    nparams = nbytes // DT_BYTES.get(t["dtype"], 2)
    groups[role(name)][0] += nbytes
    groups[role(name)][1] += 1
    total_bytes += nbytes
    total_params += nparams

print("=== where the size goes (grouped by role) ===")
print(f"{'role':32s} {'tensors':>8s} {'GB':>7s} {'% size':>7s}")
for r, (b, c) in sorted(groups.items(), key=lambda x: -x[1][0]):
    print(f"{r:32s} {c:8d} {b/1e9:7.3f} {100*b/total_bytes:6.1f}%")

print(f"\nTOTAL: {total_params/1e9:.3f} B params, {total_bytes/1e9:.3f} GB on disk")
print("(each number stored as BF16 = 2 bytes -> size = params x 2)")

# --- actually read ONE tensor's raw numbers so it's not abstract
import numpy as np
name = list(header)[0]
t = header[name]
lo, hi = t["data_offsets"]
with open(PATH, "rb") as f:
    f.seek(8 + hdr_len + lo)
    raw = f.read(min(hi - lo, 16))  # first 8 bf16 values
# bf16 -> float32: bf16 is just the top 16 bits of a float32
u16 = np.frombuffer(raw, dtype=np.uint16)
f32 = (u16.astype(np.uint32) << 16).view(np.float32)
print(f"\n=== first 8 raw weights of '{name}' {t['shape']} ===")
print(f32)
print("\nThat's it -- the whole file is ~1.5 billion of these numbers, packed back to back.")
