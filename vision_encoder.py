"""
The model's EYES: a frozen SigLIP ViT that turns an image into a sequence of
patch embeddings the backbone can attend to.

    image --224x224--> [P patches, 768]   (P = 196 for patch16-224)

Those patch vectors get projected into the backbone's 896-d space by
VisionProjector (see projectors.py). Symmetric to audio_in_encoder.py (the ears)
and audio_codec.py (the mouth). Frozen: no gradients; we train only the projector.

"Visual thinking, not drawing": these vectors sit in the same sequence as the
text, so the backbone reasons over them directly -- no image decoder needed.
"""
import torch
from PIL import Image
from transformers import SiglipVisionModel, AutoProcessor

SIGLIP_ID = "google/siglip-base-patch16-224"
ENC_DIM = 768          # siglip-base hidden size


class VisionEncoder:
    def __init__(self, device="cuda"):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(SIGLIP_ID)
        self.model = SiglipVisionModel.from_pretrained(SIGLIP_ID).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, image):
        """image path or PIL.Image -> FloatTensor [P, 768] patch embeddings."""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        inputs = self.proc(images=image, return_tensors="pt").to(self.device)
        out = self.model(**inputs).last_hidden_state      # [1, P, 768]
        return out[0].float().cpu()


if __name__ == "__main__":
    import sys
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = VisionEncoder(device=dev)
    src = sys.argv[1] if len(sys.argv) > 1 else r"A:\aimodel\samples\img0.png"
    emb = enc.encode(src)
    print(f"[img] {src}")
    print(f"[emb] {tuple(emb.shape)}  (patches, dim)  dtype={emb.dtype}")
    print(f"[emb] mean={emb.mean():.3f} std={emb.std():.3f}  -> encoder is alive")
