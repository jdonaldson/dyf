"""Do the pre-registrations match their recorded hashes once the later Deviations text is put back to "(none yet)"?"""

import hashlib
import re  # noqa: F401
from pathlib import Path

F = Path("/Users/jdonaldson/Projects/dyf/benchmarks/nn_growth_2026_12")
for doc, rec in [
    ("growing-tree-as-network-memory-preregistration.md", "growing-tree-preregistration.sha256"),
    ("matched-memory-growth-rerun-preregistration.md", "matched-memory-preregistration.sha256"),
    ("tree-trust-gate-for-knn-preregistration.md", "tree-trust-gate-preregistration.sha256"),
    ("growing-adapter-routing-preregistration.md", "growing-adapter-preregistration.sha256"),
    ("tree-curated-knn-memory-preregistration.md", "tree-curated-knn-memory-preregistration.sha256"),
]:
    s = (F / doc).read_text()
    want = (F / rec).read_text().split()[0]
    head, sep, _ = s.partition("## Deviations\n")
    rebuilt = head + sep + "\n(none yet)\n" if sep else s
    for name, text in (("as is", s), ("deviations reset", rebuilt)):
        got = hashlib.sha256(text.encode()).hexdigest()
        print(f"{doc[:40]:40s} {name:17s} {'MATCH' if got == want else 'differs'}")
