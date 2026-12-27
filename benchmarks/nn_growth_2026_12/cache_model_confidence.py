"""Model entropy and top probability per token, recomputed from cached final states. Usage: PIECE... [--device mps]"""

import argparse
import time

import numpy as np
import torch
from stream_memory_arms import C
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("pieces", nargs="+")
p.add_argument("--device", default="cpu")
a = p.parse_args()
head = (
    AutoModelForCausalLM.from_pretrained(C / "smollm2-360m-base", dtype=torch.float32)
    .lm_head.weight.detach()
    .to(a.device)
)
for piece in a.pieces:
    z, t0, H, M, L = np.load(C / f"{piece}.npz"), time.time(), [], [], []
    keys, tgt = z["keys"], torch.from_numpy(z["tgt"]).long()
    for i in range(0, len(keys), 2048):
        lp = (torch.from_numpy(keys[i : i + 2048].astype(np.float32)).to(a.device) @ head.T).log_softmax(-1)
        H.append(-(lp.exp() * lp).sum(-1).cpu().numpy())
        M.append(lp.max(-1).values.exp().cpu().numpy())
        L.append(lp.gather(-1, tgt[i : i + 2048, None].to(a.device))[:, 0].cpu().numpy())
    gap = np.abs(np.concatenate(L) - z["lp"])  # recomputed log-probs must match the ones cached with the states
    print(piece, f"max |dlp| {gap.max():.4f} mean {gap.mean():.5f} {time.time() - t0:.0f}s", flush=True)
    assert gap.mean() < 0.005
    np.savez(C / f"{piece}_confidence.npz", entropy=np.concatenate(H), top=np.concatenate(M))
