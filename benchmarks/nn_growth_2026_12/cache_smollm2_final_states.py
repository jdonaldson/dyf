"""Cache final normed hidden states, next tokens and LM log-probs for one or more text pieces.

Usage: cache_smollm2_final_states.py --threads 2 S0 S1 ...   (or --smoke to time a few windows)
Pieces: news_fit, wiki_tune, and S/X/P 0..3 (SEC, arXiv, Python); pieces of a domain share no document.
S0f0, S0f1: fresh text for the rerun, the next two blocks of split S0 after the documents piece S0 used.
"""

import argparse
import glob
import hashlib
import os
import sysconfig
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

P = Path("/Users/jdonaldson/Projects")
META = P / "semantic-proprioception-paper/experiments/data"
OUT = Path.home() / ".cache/dyf_nn_growth_2026_12"
MODEL = OUT / "smollm2-360m-base"
W = 512
WINDOWS = {"news_fit": 137, "wiki_tune": 79}  # test pieces: 196 windows = 100,352 tokens


def side(key, k):
    return int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % k


def documents(piece):
    """Yield texts for a piece in a fixed shuffled order."""
    rng = np.random.default_rng(int(hashlib.sha256(piece.encode()).hexdigest()[:8], 16))
    if piece in WINDOWS:
        f = "news_metadata" if piece == "news_fit" else "wikipedia_metadata"
        texts = pl.read_parquet(META / f"{f}.parquet", columns=["text"])["text"].to_list()
    elif piece[0] == "X":
        t = pl.read_parquet(META / "arxiv_metadata.parquet", columns=["text"])["text"].unique(maintain_order=True)
        texts = [x for x in t if x and side(x, 4) == int(piece[1])]
    elif piece[0] == "S":  # split by ticker so a returning segment is a new set of companies
        d = pl.read_parquet(P / "sec10quant/data/filing_paragraphs.parquet", columns=["ticker", "text"])
        keep = [t for t in d["ticker"].unique().sort() if side(t, 4) == int(piece[1])]
        texts = d.filter(pl.col("ticker").is_in(keep))["text"].to_list()
    else:
        roots = [sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["purelib"]]
        seen, texts = set(), []
        for r in roots:
            for f in sorted(glob.glob(r + "/**/*.py", recursive=True)):
                if side(os.path.relpath(f, r), 4) - int(piece[1]) or os.path.getsize(f) < 2000:
                    continue
                s = Path(f).read_text(errors="ignore")
                h = hashlib.sha256(s.encode()).digest()
                if h not in seen:
                    seen.add(h)
                    texts.append(s[:20000])  # no single file dominates
    for i in rng.permutation(len(texts)):
        yield texts[i]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("pieces", nargs="+")
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--device", default="cpu")
    a.add_argument("--smoke", action="store_true")
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

    def score(m, dev, inp, tgt):
        h = m.model(input_ids=torch.from_numpy(inp).to(dev)).last_hidden_state
        y = torch.from_numpy(tgt).to(dev)[..., None]
        lp = m.lm_head(h).log_softmax(-1).gather(-1, y)[..., 0]
        return h.cpu().numpy(), lp.cpu().numpy()

    for piece in a.pieces:
        out = OUT / f"{piece}.npz"
        if out.exists() and not a.smoke:
            print(piece, "cached", flush=True)
            continue
        nw = 8 if a.smoke else WINDOWS.get(piece, 196)
        base, _, f = piece.partition("f") if piece not in WINDOWS else (piece, "", "")
        ids, skip = [], int(f) + 1 if f else 0  # a block ends with its last whole document
        for t in documents(base):
            ids += tok(t, truncation=False, verbose=False)["input_ids"] + [tok.eos_token_id]
            if len(ids) > nw * W:
                if not skip:
                    break
                ids, skip = [], skip - 1
        assert len(ids) > nw * W, f"{piece}: only {len(ids)} tokens"
        x = np.array(ids[: nw * W + 1])
        inp, tgt = x[:-1].reshape(nw, W), x[1:].reshape(nw, W)
        keys, lps, t0 = [], [], time.time()
        with torch.inference_mode():
            if a.device != "cpu":  # the accelerator must reproduce CPU before it is trusted
                h0, lp0 = score(model.to("cpu"), "cpu", inp[:2], tgt[:2])
                model.to(a.device)
                h1, lp1 = score(model, a.device, inp[:2], tgt[:2])
                cos = (h0 * h1).sum(-1) / np.linalg.norm(h0, axis=-1) / np.linalg.norm(h1, axis=-1)
                print(f"{piece} parity: max |dlp| {np.abs(lp0 - lp1).max():.5f}, min cos {cos.min():.6f}", flush=True)
                assert np.abs(lp0 - lp1).max() < 0.02 and cos.min() > 0.9999
                t0 = time.time()
            for i in range(0, nw, 4):
                h, lp = score(model, a.device, inp[i : i + 4], tgt[i : i + 4])
                keys.append(h.astype(np.float16))
                lps.append(lp)
                if i < 8 or i % 40 == 0:
                    print(
                        f"{piece} window {i}/{nw} nll {-lp.mean():.3f} "
                        f"{(i + 4) * W / (time.time() - t0):.0f} tok/s {tok.decode(inp[i][:12])!r}",
                        flush=True,
                    )
        keys = np.concatenate(keys).reshape(-1, keys[0].shape[-1])
        assert np.isfinite(keys).all()
        if a.smoke:
            continue
        tmp = OUT / f"{piece}.partial.npz"
        np.savez(tmp, keys=keys, tgt=tgt.reshape(-1).astype(np.int32), lp=np.concatenate(lps).reshape(-1))
        tmp.rename(out)
        print(f"{piece} DONE nll {-np.concatenate(lps).mean():.3f} {time.time() - t0:.0f}s", flush=True)


main()
