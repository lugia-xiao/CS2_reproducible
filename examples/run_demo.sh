#!/usr/bin/env bash
# End-to-end demo on one real tissue section: download, inspect, read a prompt, predict.
#
#   bash examples/run_demo.sh [OUTPUT_DIR]
#
# The section is mycosis fungoides skin (GEO GSE337336, 1,173 cells, CosMx 1000-plex). It was in the
# training set, so this shows how CS2 works, not how well it works. Everything but the last step runs
# without the model weights.
set -euo pipefail

OUT=${1:-demo_out}
PY=${PYTHON:-python}
mkdir -p "$OUT"
cd "$(dirname "$0")/.."

H5AD="$OUT/demo_section.h5ad"

echo "== 1. fetch the section from GEO (~360 kB)"
[ -f "$H5AD" ] || $PY examples/fetch_demo_section.py "$H5AD"

echo
echo "== 2. what CS2 reads from it (no model needed)"
$PY -m cs2 inspect --h5ad "$H5AD"

echo
echo "== 3. the exact prompt for one question (no model needed)"
$PY -m cs2 prompt --h5ad "$H5AD" --cell 0 --gene KRT14 | head -20
echo "   [...]"

echo
echo "== 4. pick the T cells and the keratinocytes next to one"
$PY - "$H5AD" "$OUT" <<'PYEOF'
import sys
import numpy as np
from cs2 import Section

sec = Section.from_h5ad(sys.argv[1])
t_cells = np.flatnonzero(np.array([sec.types[int(t)] for t in sec.ct]) == "T.cell")
# keratinocytes whose nearest neighbours include a T cell within 30 um
is_t = np.isin(sec.nbr_idx, t_cells) & (sec.nbr_dist < 30.0)
kerat = np.flatnonzero(np.array([sec.types[int(t)] for t in sec.ct]) == "Keratinocyte")
near = kerat[is_t[kerat].any(1)]
far = kerat[~is_t[kerat].any(1)]
rng = np.random.default_rng(0)
pick = np.concatenate([near[:25], rng.choice(far, 25, replace=False)])
with open(f"{sys.argv[2]}/cells.txt", "w") as f:
    f.writelines(f"{sec.cell_names[i]}\n" for i in pick)
print(f"   {len(near)} keratinocytes have a T cell within 30 um, {len(far)} do not")
print(f"   wrote 25 of each to {sys.argv[2]}/cells.txt")
PYEOF

echo
echo "== 5. predict (downloads the weights on first use)"
$PY -m cs2 predict --h5ad "$H5AD" \
    --cells "@$OUT/cells.txt" \
    --genes CXCL9,CXCL10,HLA-DRA,KRT14,KRT10,COL1A1,CD74,B2M \
    --out "$OUT/preds.csv"

echo
echo "== 6. the result"
$PY - "$OUT/preds.csv" "$H5AD" <<'PYEOF'
import sys
import numpy as np
import pandas as pd
from cs2 import Section

df = pd.read_csv(sys.argv[1])
sec = Section.from_h5ad(sys.argv[2])
t_cells = np.flatnonzero(np.array([sec.types[int(t)] for t in sec.ct]) == "T.cell")
is_t = np.isin(sec.nbr_idx, t_cells) & (sec.nbr_dist < 30.0)
near = {str(sec.cell_names[i]) for i in np.flatnonzero(is_t.any(1))}
df["near_T_cell"] = df["cell"].isin(near)
print(df.groupby(["gene", "near_T_cell"])["logit_diff"].mean().unstack().to_string())
print("\nlogit_diff is the model's evidence for 'up'. Higher next to a T cell means the model reads the")
print("neighbourhood as pushing that gene up. This section was in the training set: do not read accuracy")
print("off these numbers.")
PYEOF
