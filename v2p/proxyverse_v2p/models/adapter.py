#!/usr/bin/env python3
"""the optional SHARED trainable layer between the frozen Pi3X tokens and the three heads (dense A, trajectory B through A's
feature map, ground C): hid -> hid + up(GELU(down(LayerNorm(hid)))). `up` is zero-initialised, so the layer is the identity at step 0.
Imported by proxyverse_v2p/models/joint.py."""
import torch, torch.nn as nn, torch.nn.functional as F


class Adapter(nn.Module):
    def __init__(self, cin=2048, r=128):
        super().__init__()
        self.norm = nn.LayerNorm(cin); self.down = nn.Linear(cin, r); self.up = nn.Linear(r, cin)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(self.norm(x))))


def apply(ad, hid):
    """hid [..., 2048] float -> float32, same shape (bfloat16 autocast inside, as the heads)"""
    if ad is None: return hid
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return ad(hid.float()).float()
