"""Write a small synthetic h5ad, so the pipeline can be exercised without downloading anything.

    python examples/make_toy_section.py toy.h5ad
    cs2 inspect --h5ad toy.h5ad --organ liver
    cs2 prompt  --h5ad toy.h5ad --organ liver --cell cell_0 --gene ALB

The cells are laid out as a jittered grid of three types with real HGNC symbols and Poisson counts; one
type has a few genes switched on only near cells of another type, so a neighbourhood effect exists in
principle. It is random data: use it to check that the code runs and that prompts look right, never to
judge the model. Any number the model returns on it is noise.
"""
import sys

import numpy as np

GENES = """ALB APOA1 APOA2 SERPINA1 TF HP FGA FGB FGG CYP2E1 CYP3A4 ASGR1 HNF4A TTR APOC3 AMBP
CD74 C1QA C1QB C1QC CSF1R MRC1 LYZ TYROBP FCER1G AIF1 ITGAM CD68 MARCO VSIG4 CLEC4F TIMD4
PECAM1 VWF CDH5 CLEC4G STAB2 LYVE1 FLT1 KDR ENG CAV1 EGFL7 RAMP2 AQP1 CLDN5 SOX18 TIE1
ACTB GAPDH B2M TMSB4X EEF1A1 RPL13A RPS18 HSPA8 UBC PPIA MYL6 TPM4 VIM FTL FTH1 SRGN""".split()

TYPES = ["Hepatocyte", "Kupffer cell", "Endothelial cell"]
PROGRAM = {                      # genes each type expresses strongly
    "Hepatocyte": slice(0, 16),
    "Kupffer cell": slice(16, 32),
    "Endothelial cell": slice(32, 48),
}
NICHE_GENES = ["CD74", "C1QA", "LYZ"]     # switched on in hepatocytes that sit next to a Kupffer cell


def make(path, n_side=22, seed=0):
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(n_side), np.arange(n_side))
    xy = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64) * 14.0
    xy += rng.normal(0, 2.0, xy.shape)                 # micrometres
    n = xy.shape[0]
    ct = rng.choice(len(TYPES), size=n, p=[0.6, 0.2, 0.2])

    lam = np.full((n, len(GENES)), 0.15)
    for t, name in enumerate(TYPES):
        rows = ct == t
        lam[np.ix_(rows, np.arange(len(GENES))[PROGRAM[name]])] = 6.0
    lam[:, 48:] = 3.0                                   # housekeeping, everywhere

    # a real neighbourhood effect: hepatocytes within 25 um of a Kupffer cell switch on NICHE_GENES
    from scipy.spatial import cKDTree
    kup = np.flatnonzero(ct == 1)
    near = cKDTree(xy[kup]).query(xy, k=1)[0] < 25.0
    hit = near & (ct == 0)
    for g in NICHE_GENES:
        lam[hit, GENES.index(g)] = 5.0

    X = rng.poisson(lam).astype(np.float32)
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(n)])
    obs["cell_type"] = pd.Categorical([TYPES[t] for t in ct])
    obs["organ"] = "liver"
    obs["near_kupffer"] = hit
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=GENES))
    a.obsm["spatial"] = xy.astype(np.float32)
    a.uns["section_name"] = "toy_liver"
    a.write_h5ad(path)
    print(f"wrote {path}: {n} cells, {len(GENES)} genes, {len(TYPES)} cell types, "
          f"{hit.sum()} hepatocytes next to a Kupffer cell")
    return a


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "toy.h5ad")
