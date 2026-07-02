"""
Projectors: the small TRAINABLE bridges that map a frozen encoder's output into
the backbone's 896-d embedding space. These (plus optional LoRA) are the only
new weights we train -- the encoders and backbone stay frozen.

AudioInProjector: [T, 512 whisper] --downsample x4 + MLP--> [T/4, 896]
VisionProjector : [P, 768 siglip]  --MLP-->                 [P,   896]
"""
import torch
import torch.nn as nn


class AudioInProjector(nn.Module):
    def __init__(self, in_dim=512, out_dim=896, stride=4):
        super().__init__()
        # strided conv both downsamples the frame rate and projects the channels
        self.down = nn.Conv1d(in_dim, out_dim, kernel_size=stride, stride=stride)
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(out_dim, out_dim))
        self.norm = nn.LayerNorm(out_dim)   # keep output near the embedding scale

    def forward(self, x):                    # x: [T, in_dim]
        x = x.transpose(0, 1).unsqueeze(0)   # [1, in_dim, T]
        x = self.down(x)                     # [1, out_dim, T/stride]
        x = x.squeeze(0).transpose(0, 1)     # [T/stride, out_dim]
        return self.norm(self.mlp(x))        # [T/stride, out_dim]


class VisionProjector(nn.Module):
    def __init__(self, in_dim=768, out_dim=896):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):                    # x: [P, in_dim]
        return self.norm(self.mlp(x))        # [P, out_dim]
