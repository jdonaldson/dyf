#!/bin/zsh
# Development runs for the tree-curated kNN memory (see its pre-registration). One GPU job at a time.
# usage: run_curated_knn_development.sh KEEP ARM...   (no ARM: every dyf/kmeans K x RHO combination)
D=/Users/jdonaldson/Projects/dyf/benchmarks/nn_growth_2026_12
PY=/Users/jdonaldson/Projects/dyf/.venv/bin/python
keep=$1; shift
arms=("$@")
if (( ${#arms} == 0 )); then
  for p in dyf kmeans; do for K in 256 1024; do for r in 0.0 0.25 0.5 0.75; do arms+=("$p:$K:$r"); done; done; done
fi
# STREAMS overrides the development streams, e.g. STREAMS="SXPS-f0 XPSX-f0 ..." for the fresh test text
for s in ${=STREAMS:-SXPS-0 XPSX-0 PSXP-0 SXPS-1 XPSX-1 PSXP-1}; do
  PYTHONPATH=$D $PY $D/curated_knn_memory.py run $keep $s "${arms[@]}" || exit 1
done
tput bel
