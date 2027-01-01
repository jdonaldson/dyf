"""Run the README's examples for .dyf files as printed. CI also runs this with only dyf[lazy] installed."""

import re
from pathlib import Path

import numpy as np
import pytest

README = (Path(__file__).parent.parent / "README.md").read_text()


def _example(containing):
    found = [b for b in re.findall(r"```python\n(.*?)```", README, re.S) if containing in b]
    assert len(found) == 1, (containing, len(found))
    return found[0]


@pytest.mark.parametrize("containing", ["resolution=32.0)", "decode_members"])
def test_example_runs(containing, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 32))[rng.integers(20, size=1500)] + 0.4 * rng.normal(size=(1500, 32))
    X[1000:] = X[:500]
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    names = {"np": np, "embeddings": X, "layout_2d": X[:, :2], "query": X[0]}
    exec(_example(containing), names)
    if containing == "decode_members":
        assert names["also_matched"].tolist() == [1000]
    else:
        assert len(names["labels"]) == len(X)
