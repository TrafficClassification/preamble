import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
device = 'cuda'
vocab, width, heads, kv_heads, head_dim, intermediate = 3000, 448, 14, 7, 32, 1152
class Norm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight, 1e-6).to(x.dtype)


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.post = Norm(width), Norm(width)
        self.qnorm, self.knorm = Norm(head_dim), Norm(head_dim)
        self.qkv = nn.Linear(width, (heads + 2 * kv_heads)*head_dim, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 2 * intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x, cos, sin):
        batch, length, _ = x.shape
        packed = self.qkv(self.norm(x)).reshape(batch, length, -1, head_dim).transpose(1, 2)
        q, k, v = packed.split([heads, kv_heads, kv_heads], dim=1)
        q = rotary(self.qnorm(q), cos, sin)
        k = rotary(self.knorm(k), cos, sin).repeat_interleave(heads // kv_heads, dim=1)
        v = v.repeat_interleave(heads // kv_heads, dim=1)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(batch, length, -1))
        gate, up = self.up(self.post(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.norm = Norm(width)
        f = 1_000_000 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(1024).float(), f).repeat(1, 2)
        self.register_buffer("cos", angles.cos().bfloat16(), persistent=False)
        self.register_buffer("sin", angles.sin().bfloat16(), persistent=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, tokens):
        x = self.emb(tokens).to(torch.bfloat16)
        for block in self.blocks:
            x = block(x, self.cos[:tokens.size(1)], self.sin[:tokens.size(1)])
        return self.norm(x)

    def logits(self, h):
        return F.linear(h, self.emb.weight)


def save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_json(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def buckets(lengths, rng, budget):
    batches = []
    groups = (lengths + 31) // 32
    for group in np.unique(groups):
        indices = np.flatnonzero((groups == group) & (lengths > 1))
        rng.shuffle(indices)
        size = max(1, min(128, budget // max(1, int(group) * 32)))
        batches.extend(indices[i:i+size] for i in range(0, len(indices), size))
    rng.shuffle(batches)
    return batches


def shuffled_batches(make_batch_list):
    while True:
        yield from make_batch_list()


def next_token_loss(model, tokens, lengths, rows):
    x = tokens[torch.as_tensor(rows, device=device), :lengths[rows].max()].long()
    y = x[:, 1:]
    valid = y != 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(x[:, :-1])
        return F.cross_entropy(model.logits(h[valid]), y[valid])


