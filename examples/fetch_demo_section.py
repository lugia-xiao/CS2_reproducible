"""Download one real tissue section from GEO and write the h5ad CS2 expects.

    python examples/fetch_demo_section.py demo_section.h5ad

The section is GSM9853382 (`MF_Patient06_patch`) of GSE337336 — mycosis fungoides lesional skin on a
CosMx 1000-plex panel, with the authors' own cell-type calls. It is the smallest section of the smallest
dataset CS2 was trained on: 1,173 cells and three files totalling about 360 kB, so the whole demo
downloads in a second and runs on a laptop.

**It was in the training set.** Choose it to see the mechanics end to end, never to judge accuracy — the
model saw these cells. For a held-out read, use a section from one of the five test datasets
(10x_Ovarian_XeniumPrime5K, Bruker_NSCLC_CosMx, GSE250346_IPF_Lung_Xenium, GSE283625_Jpouch_CosMx,
Liver_MERFISH_Dryad) or your own data.

What this script does, and where it differs from the real pipeline:

* counts from `exprMat_file`, cells keyed `<fov>_<cell_ID>`; cell_ID 0 is the unassigned background
* cell types from `metadata_file`'s `InSituTypeIDs2` column — the authors' annotation; unlabelled cells
  are dropped, as in training
* coordinates from `x_slide_mm` / `y_slide_mm`, times 1000 to get micrometres
* control probes (`NegPrb*`, `SystemControl*`, ...) dropped
* gene symbols are harmonized with `RENAMES` below — the 24 of this panel's 1,000 symbols that the
  training pipeline's HGNC mapping changed, 18 of them probes that cover several genes
  (`CCL3/L1/L3` -> `CCL3/CCL3L1/CCL3L3`) and 6 superseded symbols (`AATK` -> `LMTK1`). The prompt is
  text, so a symbol the model never saw is simply a different word to it; shipping the table keeps this
  demo on exactly the vocabulary the weights were trained on. For your own data, map symbols against a
  pinned HGNC release, as the training pipeline did.

The result was checked against the full pipeline's own output for this sample: the same 1,173 cells, the
same cell types, coordinates equal to the micrometre, and identical counts. `obs['dataset_id']` and
`obs['sample_id']` are kept because the cell-sentence tie-break is seeded on them, so CS2 rebuilds the
very sentences, type averages, neighbours and contact flags that training used.
"""
import gzip
import hashlib
import os
import re
import sys
import urllib.request

import numpy as np

GSM = "GSM9853382"
SAMPLE = "MF_Patient06_patch"
BASE = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9853nnn/{GSM}/suppl"
FILES = {                                  # md5 of the copies this demo was written against
    "exprMat_file.csv.gz": "2e93dc14ce3349de96548885b1ced339",
    "metadata_file.csv.gz": "90eb4886a53711799484cb1b537d0c34",
}
# panel symbol -> the HGNC-harmonized symbol the model was trained on (this panel's 24 differences)
RENAMES = {
    "AATK": "LMTK1", "DDX58": "RIGI", "IL1RL1": "IL33R", "LINC01857": "SAILR",
    "NDUFA4L2": "COXFA4L2", "CCL3/L1/L3": "CCL3/CCL3L1/CCL3L3", "CCL4/L1/L2": "CCL4/CCL4L1/CCL4L2",
    "CXCL1/2/3": "CXCL1/CXCL2/CXCL3", "EIF5A/L1": "EIF5A/EIF5AL1", "FCGR3A/B": "FCGR3A/FCGR3B",
    "HBA1/2": "HBA1/HBA2", "HCAR2/3": "HCAR2/HCAR3", "HLA-DQB1/2": "HLA-DQB1/HLA-DQB2",
    "HSPA1A/B": "HSPA1A/HSPA1B", "IFNA1/13": "IFNA1/IFNA13", "IFNL2/3": "IFNL2/IFNL3",
    "KRT6A/B/C": "KRT6A/KRT6B/KRT6C", "MAP1LC3B/2": "MAP1LC3B/MAP1LC3B2", "MZT2A/B": "MZT2A/MZT2B",
    "PF4/V1": "PF4/PF4V1", "SAA1/2": "SAA1/SAA2", "TNXA/B": "TNXA/TNXB",
    "TPSAB1/B2": "TPSAB1/TPSB2", "XCL1/2": "XCL1/XCL2",
}
CONTROL = re.compile(
    r"^(NegPrb|Neg_?Prb|NegControl|Negative|neg_?control|SystemControl|BLANK|Blank|Unassigned|Deprecated|"
    r"Intergenic|antisense_|FalseCode|NegCtrl|Ctrl_|CONTROL|control_|background|NoCode)", re.I)


def download(dest_dir, check_md5=True):
    os.makedirs(dest_dir, exist_ok=True)
    out = {}
    for suffix, want in FILES.items():
        name = f"{GSM}_{SAMPLE}_{suffix}"
        path = os.path.join(dest_dir, name)
        if not os.path.exists(path):
            print(f"  downloading {name}")
            urllib.request.urlretrieve(f"{BASE}/{name}", path)       # noqa: S310 - fixed https host
        got = hashlib.md5(open(path, "rb").read()).hexdigest()
        if check_md5 and want and got != want:
            print(f"  note: {name} md5 is {got}, expected {want} — GEO may have re-released the file")
        out[suffix] = path
    return out


def build(paths, out_path):
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    # both files key cells as c_<slide>_<fov>_<cell>; cell 0 is unassigned background
    md = pd.read_csv(paths["metadata_file.csv.gz"], low_memory=False)
    md.index = md["cell_ID"].astype(str)

    ex = pd.read_csv(paths["exprMat_file.csv.gz"], low_memory=False)
    ex.columns = [str(c).strip('"') for c in ex.columns]
    id_col = "cell_id" if "cell_id" in ex.columns else "cell_ID"
    genes = [c for c in ex.columns if c not in {"fov", "cell_id", "cell_ID"}]
    ids = ex[id_col].astype(str)
    ex = ex[ids.str.rsplit("_", n=1).str[-1].astype(int) != 0]
    ex.index = ex[id_col].astype(str)

    keep_genes = [g for g in genes if not CONTROL.search(g)]
    print(f"  {len(genes)} features -> {len(keep_genes)} genes ({len(genes) - len(keep_genes)} controls dropped)")
    final_genes = [RENAMES.get(g, g) for g in keep_genes]
    n_renamed = sum(1 for g in keep_genes if g in RENAMES)
    print(f"  {n_renamed} symbols harmonized to the names the model was trained on")

    common = [i for i in ex.index if i in md.index]
    X = sp.csr_matrix(ex.loc[common, keep_genes].to_numpy(dtype=np.float32))
    obs = md.loc[common].copy()

    ct = obs["InSituTypeIDs2"].astype(str)
    labelled = ct.notna() & (ct.str.strip() != "") & (~ct.str.lower().isin(["nan", "none"]))
    X, obs, ct = X[labelled.values], obs[labelled.values], ct[labelled.values]
    print(f"  {len(common)} cells -> {X.shape[0]} with a cell-type label")

    xy = obs[["x_slide_mm", "y_slide_mm"]].to_numpy(dtype=np.float64) * 1000.0     # mm -> um

    out = ad.AnnData(X=X, obs=pd.DataFrame(index=pd.Index(
        [f"GSE337336_MF_CosMx|{GSM}_{SAMPLE}|{i}" for i in obs.index], name="cell_id")),
        var=pd.DataFrame(index=pd.Index(final_genes, name="gene")))
    out.var["panel_name"] = keep_genes
    out.obs["cell_type"] = pd.Categorical(ct.values)
    out.obs["organ"] = "skin"
    out.obs["fov"] = obs["fov"].values
    # these two are what the cell-sentence tie-break is seeded on, so keeping them makes this section's
    # sentences identical to the ones the model was actually trained on
    out.obs["dataset_id"] = "GSE337336_MF_CosMx"
    out.obs["sample_id"] = f"{GSM}_{SAMPLE}"
    out.obsm["spatial"] = xy.astype(np.float32)
    out.uns["section_name"] = f"{GSM}_{SAMPLE}"
    out.uns["source"] = dict(dataset="GSE337336_MF_CosMx", sample=f"{GSM}_{SAMPLE}",
                             technology="CosMx", panel="CosMx Human Universal Cell Characterization 1000-plex",
                             organ="skin", disease="mycosis fungoides",
                             url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE337336",
                             note="in the CS2 training set; coordinates in micrometres; "
                                  "gene symbols harmonized to the training vocabulary; "
                                  "var['panel_name'] keeps the panel's own names")
    out.write_h5ad(out_path)
    span = xy.max(0) - xy.min(0)
    print(f"wrote {out_path}: {out.n_obs} cells, {out.n_vars} genes, "
          f"{out.obs['cell_type'].nunique()} cell types, {span[0]:.0f} x {span[1]:.0f} um")
    return out


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else "demo_section.h5ad"
    cache = os.environ.get("CS2_DEMO_CACHE") or os.path.join(os.path.dirname(out_path) or ".", "demo_raw")
    print(f"GSE337336 {GSM} {SAMPLE} -> {out_path}")
    build(download(cache), out_path)
