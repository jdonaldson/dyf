"""Embed every distinct arXiv title + abstract with all-MiniLM-L6-v2, for the larger-size k-means tests.

Texts come from the local copy of mteb/arxiv-clustering-p2p, exact repeats removed. They are shuffled once with a
fixed seed, so the first N rows of the result are a random sample of N papers and smaller sizes nest in larger ones.

Usage:
    probe   time 8,192 texts (after a warm-up) and print the projected full run; saves nothing
    run     embed in shards of 32,768, skipping shards already on disk, then check and merge
"""

import glob
import hashlib
import json
import os
import pathlib
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow as pa
import torch
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SOURCE = pathlib.Path.home() / ".cache/huggingface/datasets/mteb___arxiv-clustering-p2p"
OUT = pathlib.Path.home() / ".cache/dyf_arxiv_628k_minilm_2026_12_27"
MERGED = OUT / "arxiv_all_minilm_l6_v2_shuffled.npy"
SHARD, SEED, BATCH = 32768, 0, 256


def texts():
    unique = {}
    for path in sorted(glob.glob(f"{SOURCE}/**/*.arrow", recursive=True)):
        with pa.memory_map(path) as src:
            for batch in pa.ipc.open_stream(src):
                for row in batch.column("sentences"):
                    unique.update(dict.fromkeys(row.as_py()))
    all_texts = list(unique)
    order = np.random.default_rng(SEED).permutation(len(all_texts))
    return [all_texts[i] for i in order]


def encoder():
    if not torch.backends.mps.is_available():
        sys.exit("Metal is not available here (the sandbox hides it); refusing to fall back to the CPU")
    model = SentenceTransformer(MODEL, device="mps")
    print("max tokens", model.max_seq_length, flush=True)
    return lambda t: model.encode(
        t, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype(np.float32)


def probe():
    t = texts()
    enc = encoder()
    enc(t[:1024])
    start = time.perf_counter()
    enc(t[1024 : 1024 + 8192])
    rate = 8192 / (time.perf_counter() - start)
    print(f"{len(t)} texts, {rate:.0f} per second, full run about {len(t) / rate / 60:.0f} minutes")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    t = texts()
    n = len(t)
    digest = hashlib.sha256("\0".join(t).encode("utf-8", "surrogatepass")).hexdigest()
    info = {"model": MODEL, "texts": n, "seed": SEED, "text_order_sha256": digest}
    meta = OUT / "arxiv_text_order_and_model.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == info, "shards on disk came from different texts or settings"
    meta.write_text(json.dumps(info, indent=1))
    enc = encoder()
    paths, begin = [], time.perf_counter()
    for a in range(0, n, SHARD):
        path = OUT / f"shard_{a:07d}.npy"
        paths.append(path)
        if path.exists():
            continue
        x = enc(t[a : a + SHARD])
        tmp = OUT / f"partial_{a:07d}.npy"
        np.save(tmp, x)
        tmp.rename(path)
        print(f"rows {a}-{a + len(x)} of {n}, {time.perf_counter() - begin:.0f} s, {t[a][:60]!r}", flush=True)
    merged = np.concatenate([np.load(p) for p in paths])
    assert merged.shape == (n, 384) and np.isfinite(merged).all()
    assert np.abs(np.linalg.norm(merged, axis=1) - 1).max() < 1e-3
    # Rows must still line up with their texts: re-embed a random few and compare.
    pick = np.random.default_rng(1).choice(n, 256, replace=False)
    again = enc([t[i] for i in pick])
    worst = float((again * merged[pick]).sum(1).min())
    assert worst > 0.999, f"row/text mismatch, worst cosine {worst}"
    np.save(MERGED, merged)
    print(f"saved {MERGED} {merged.shape}, worst re-embed cosine {worst:.6f}")


if __name__ == "__main__":
    {"probe": probe, "run": run}[sys.argv[1]]()
