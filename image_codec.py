"""
Tiny VQ-VAE image codec — the image analog of EnCodec (the "eyes/hand").

    image 32x32x3  --encoder-->  8x8 grid of latents  --quantize-->  64 code ids
    64 code ids    --decoder-->  image 32x32x3

We train it from scratch (no pretrained VQGAN available offline) on the
procedurally generated shapes. Then the language model's vocabulary is extended
with these 256 code ids, exactly like the audio codec tokens.

Layout (shared with the LM): image code c at grid position -> global id
    IMG_BASE + c        (IMG_BASE set by extend_vocab_img.py, persisted to config)
"""
import os, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SIZE = 32
LATENT = 8            # 8x8 = 64 tokens per image
DIM = 64              # embedding dim
K = 256               # codebook size
N_TOKENS = LATENT * LATENT   # 64
WEIGHTS = r"A:\aimodel\image_vqvae.pt"


class VQVAE(nn.Module):
    def __init__(self, dim=DIM, k=K):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),      # 32->16
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),     # 16->8
            nn.Conv2d(64, dim, 3, 1, 1),               # 8x8xdim
        )
        self.codebook = nn.Embedding(k, dim)
        self.codebook.weight.data.uniform_(-1.0 / k, 1.0 / k)
        self.dec = nn.Sequential(
            nn.Conv2d(dim, 64, 3, 1, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),  # 8->16
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh(),   # 16->32
        )
        self.k = k

    def quantize(self, z):
        # z: [B, dim, H, W] -> nearest codebook entry
        B, C, H, W = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, C)               # [BHW, dim]
        d = (zf.pow(2).sum(1, keepdim=True)
             - 2 * zf @ self.codebook.weight.t()
             + self.codebook.weight.pow(2).sum(1))
        idx = d.argmin(1)                                       # [BHW]
        zq = self.codebook(idx).view(B, H, W, C).permute(0, 3, 1, 2)
        return zq, idx.view(B, H, W)

    def forward(self, x):
        z = self.enc(x)
        zq, idx = self.quantize(z)
        # VQ losses (codebook + commitment) with straight-through estimator
        codebook_loss = F.mse_loss(zq, z.detach())
        commit_loss = F.mse_loss(z, zq.detach())
        zq_st = z + (zq - z).detach()
        recon = self.dec(zq_st)
        return recon, codebook_loss + 0.25 * commit_loss, idx


# ---- image <-> tensor helpers -------------------------------------------
def load_img(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE)), np.float32)
    return torch.from_numpy(a / 127.5 - 1.0).permute(2, 0, 1)     # [3,32,32] in [-1,1]


def save_img(path, t):
    a = ((t.clamp(-1, 1).permute(1, 2, 0).cpu().numpy() + 1) * 127.5).astype(np.uint8)
    Image.fromarray(a).save(path)


class ImageCodec:
    """thin wrapper mirroring AudioCodec: encode/decode + id (un)flatten."""
    def __init__(self, device="cuda", weights=WEIGHTS):
        self.device = device
        self.vq = VQVAE().to(device).eval()
        if weights and os.path.exists(weights):
            self.vq.load_state_dict(torch.load(weights, map_location=device))

    @torch.no_grad()
    def encode(self, img_t):
        z = self.vq.enc(img_t[None].to(self.device))
        _, idx = self.vq.quantize(z)
        return idx[0].flatten().cpu()               # [64] ints 0..K-1

    @torch.no_grad()
    def decode(self, codes):
        idx = codes.view(1, LATENT, LATENT).to(self.device)
        zq = self.vq.codebook(idx).permute(0, 3, 1, 2)
        return self.vq.dec(zq)[0].cpu()

    @staticmethod
    def codes_to_ids(codes, base):
        return [base + int(c) for c in codes]

    @staticmethod
    def ids_to_codes(ids, base):
        arr = np.clip(np.array(ids, np.int64) - base, 0, K - 1)
        return torch.from_numpy(arr)


def train_vqvae(img_dir=r"A:\aimodel\img_corpus", steps=1500, bs=32, lr=3e-4,
                device="cuda"):
    paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    data = torch.stack([load_img(p) for p in paths])            # [N,3,32,32]
    print(f"[vqvae] {len(data)} images", flush=True)
    vq = VQVAE().to(device).train()
    opt = torch.optim.Adam(vq.parameters(), lr=lr)
    N = len(data)
    for step in range(1, steps + 1):
        sel = torch.randint(0, N, (bs,))
        x = data[sel].to(device)
        recon, vqloss, idx = vq(x)
        rloss = F.mse_loss(recon, x)
        loss = rloss + vqloss
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 150 == 0 or step == 1:
            usage = len(torch.unique(idx))
            print(f"  step {step:4d} | recon {rloss.item():.4f} | vq {vqloss.item():.4f} "
                  f"| codes used {usage}/{K}", flush=True)
    torch.save(vq.state_dict(), WEIGHTS)
    print(f"[vqvae] saved -> {WEIGHTS}", flush=True)


if __name__ == "__main__":
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "train":
        train_vqvae(device=dev)
    else:
        # round-trip a few images with NO language model involved
        codec = ImageCodec(device=dev)
        paths = sorted(glob.glob(r"A:\aimodel\img_corpus\*.png"))[:5]
        os.makedirs(r"A:\aimodel\samples\img_rt", exist_ok=True)
        for i, p in enumerate(paths):
            img = load_img(p)
            codes = codec.encode(img)
            recon = codec.decode(codes)
            save_img(fr"A:\aimodel\samples\img_rt\rt_{i}.png", recon)
            print(f"[rt] {os.path.basename(p)} -> {len(codes)} codes "
                  f"[{int(codes.min())}..{int(codes.max())}] -> rt_{i}.png")
        print("Compare img_corpus originals vs samples/img_rt reconstructions.")
