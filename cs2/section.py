"""From an h5ad to everything a prompt needs: cell sentences, cell-type averages, neighbours, contacts.

A `Section` is one tissue section. It computes, and then holds, exactly what `prompts.neighbourhood`
asks for, under the same attribute names the training cache used, so the prompt builder is shared
between training and inference without a second implementation.

What a section is built from, and why each piece is what it is:

* **cell sentence** — the cell's gene names ordered by descending expression, ties broken at random with
  a seed derived from the section's name. Only expressed genes; the first `L` (50) are used. Ranking raw
  counts within a cell gives the same order as ranking `normalize_total` + `log1p` values, so the
  normalization does not matter here.
* **cell-type-average sentence** — the genes of one cell type ranked by their mean *normalized* expression
  in this section, zero means dropped. This is the baseline the question is asked against, and it is
  computed per section, not per dataset: the same cell type in another section of the same study has a
  different average, and mixing them would move the reference the labels were defined against.
* **neighbours** — the `k_max` (20) nearest cells in the same section by Euclidean distance in
  micrometres, the cell itself excluded, nearest first. Never across sections.
* **contact** — whether the pair is an edge of the section's Delaunay triangulation. qhull is called with
  `QJ`, which joggles the input so that every cell becomes a vertex even in degenerate configurations.

The one thing that cannot be recovered from an h5ad is the cell-type annotation, so it is required.
Neighbour cell types are named in the prompt and the central cell is represented by its type's average:
without types there is no prompt to build. Clustering the data and feeding cluster numbers in as type
names would produce a fluent prompt and a meaningless answer, so this module does not offer it.
"""
from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

TARGET_SUM = 1e4
K_MAX = 20                 # neighbours stored; the model was trained with k = 10 of them
L_MAX = 100                # genes stored per sentence; training used the first L = 50
COUNT_MAX_FOR_NORMALIZED = 20.0   # with non-integer values, max(X) above this still means raw counts


def section_seed(key: str, salt: int = 0) -> int:
    """Deterministic seed for the cell-sentence tie-break; the training cache's rule, which keyed it on
    "<dataset_id>|<sample_id>". Pass that string to reproduce a training section's sentences exactly."""
    return (zlib.crc32(str(key).encode()) + salt) % (2 ** 32)


def source_text(organ: str) -> str:
    """'liver' -> 'liver tissue'. An organ that already ends in 'tissue' is left alone."""
    o = str(organ).strip()
    return o if o.lower().endswith("tissue") else f"{o} tissue"


def type_name(t: str) -> str:
    """Strip a trailing ' cell' / ' cells', as the training prompts did: 'T cell' and 'T' both give 'T'."""
    t = str(t).strip()
    for suffix in (" cells", " cell"):
        if t.lower().endswith(suffix):
            return t[: -len(suffix)]
    return t


def normalize_csr(X):
    """normalize_total(1e4) + log1p on a copy, exactly as the training pipeline did."""
    X = sp.csr_matrix(X, dtype=np.float32, copy=True)
    tot = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    scale = np.zeros_like(tot)
    nz = tot > 0
    scale[nz] = TARGET_SUM / tot[nz]
    X = sp.csr_matrix(sp.diags(scale.astype(np.float32)) @ X)
    X.sort_indices()            # the product comes back with descending indices
    X.data = np.log1p(X.data).astype(np.float32)
    return X


def looks_like_counts(X) -> bool:
    """Does this matrix hold raw counts rather than normalized values?

    Integer values mean counts: `normalize_total` + `log1p` leaves almost nothing integral. Testing that
    is much safer than the max alone, because a small panel of a small cell can top out below 20 counts
    and would then be mistaken for normalized data and never normalized - which would silently change the
    cell-type averages the question is asked against. The max is kept as a second signal for matrices
    that are not integral, such as counts that some upstream tool has already corrected or scaled.
    """
    X = sp.csr_matrix(X)
    if X.nnz == 0:
        return True
    d = X.data
    sample = d if d.size <= 100_000 else d[:: max(1, d.size // 100_000)]
    if np.all(sample == np.rint(sample)):
        return True
    return float(d.max()) > COUNT_MAX_FOR_NORMALIZED


def cell_sentences(X, L, rng, chunk=200_000):
    """X CSR (n, G) -> int16 (n, L) of gene indices by descending value, random tie-break, -1 padding.

    The indices are sorted first. Without that, the tie-break would follow the matrix's internal column
    order, so the same data stored differently - a product that comes back descending, a file written by
    another tool - would give different sentences for the genes that tie, and ties are common in a panel
    where most counts are single digits.
    """
    X = sp.csr_matrix(X)
    if not X.has_sorted_indices:
        X = X.copy()
        X.sort_indices()
    n = X.shape[0]
    out = np.full((n, L), -1, dtype=np.int16)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        S = X[r0:r1].copy()
        S.eliminate_zeros()
        cnt = np.diff(S.indptr)
        rows = np.repeat(np.arange(r1 - r0), cnt)
        order = np.lexsort((rng.random(S.nnz), -S.data, rows))     # row, then value desc, then random
        cols = S.indices[order]
        rank = np.arange(S.nnz) - np.repeat(S.indptr[:-1], cnt)     # position within the row
        keep = rank < L
        out[r0 + rows[keep], rank[keep]] = cols[keep]
    return out


def avg_sentences(avg, L):
    """avg (T, G) -> int16 (T, L): descending, stable, zero means dropped."""
    T = avg.shape[0]
    out = np.full((T, L), -1, dtype=np.int16)
    for t in range(T):
        order = np.argsort(-avg[t], kind="stable")
        order = order[avg[t][order] > 0][:L]
        out[t, :len(order)] = order
    return out


def knn_and_contact(xy, k):
    """k nearest neighbours (self excluded, nearest first) and Delaunay-edge contact flags."""
    from scipy.spatial import Delaunay, cKDTree
    n = xy.shape[0]
    if n < 2:
        raise ValueError("a section needs at least 2 cells")
    k = min(k, n - 1)
    tree = cKDTree(xy)
    dist, idx = tree.query(xy, k=k + 1)
    dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
    me = np.arange(n)[:, None]
    is_self = idx == me
    # drop self where it was found, otherwise the farthest (happens with duplicate coordinates)
    drop = np.where(is_self.any(1), is_self.argmax(1), k)
    keep = np.ones_like(idx, dtype=bool)
    keep[np.arange(n), drop] = False
    idx = idx[keep].reshape(n, k)
    dist = dist[keep].reshape(n, k)
    contact = np.zeros((n, k), dtype=bool)
    if n >= 4:                      # a 2-D Delaunay triangulation needs at least 3 points; QJ needs room
        tri = Delaunay(xy, qhull_options="QJ Qbb Pp")
        indptr, nb = tri.vertex_neighbor_vertices
        src = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        keys = np.sort(src * n + nb.astype(np.int64))
        q = (np.arange(n, dtype=np.int64)[:, None] * n + idx.astype(np.int64)).ravel()
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        contact = (keys[pos] == q).reshape(n, k)
    return idx.astype(np.int32), dist.astype(np.float32), contact


@dataclass
class Neighbor:
    """One neighbour as the prompt sees it."""
    distance_um: float
    contact: bool
    cell_type: str
    genes: list[str] | None = None      # its own sentence; None for a neighbour of the central cell's type

    def as_tuple(self, central_type: str):
        same = type_name(self.cell_type) == type_name(central_type)
        return (float(self.distance_um), bool(self.contact), same, type_name(self.cell_type),
                None if same else list(self.genes or []))


@dataclass
class Neighborhood:
    """A neighbourhood built by hand, for asking about a cell that is not in any h5ad.

        nb = Neighborhood(
            cell_type="Portal Hep",
            organ="liver",
            type_average_genes=["ALB", "APOA1", "SERPINA1", ...],     # ranked, the central cell's baseline
            neighbors=[Neighbor(12.4, True,  "Kupffer cell", ["CD74", "C1QA", ...]),
                       Neighbor(18.1, False, "Portal Hep")],          # same type: no genes needed
        )

    `type_average_genes` is the ranked cell-type-average sentence and is what the answer is relative to.
    Taking it from a real section of the same tissue (`Section.avg_sentence`) keeps the question the one
    the model was trained on; an arbitrary gene list will be answered, but against an arbitrary baseline.
    """
    cell_type: str
    type_average_genes: list[str]
    neighbors: list[Neighbor]
    organ: str = "tissue"

    def to_dict(self, k: int | None = None, L: int = 50) -> dict:
        nbrs = self.neighbors[:k] if k else self.neighbors
        return dict(ct_name=type_name(self.cell_type), source=source_text(self.organ),
                    avg=list(self.type_average_genes)[:L],
                    nbrs=[n.as_tuple(self.cell_type) for n in nbrs])


@dataclass
class Section:
    """One tissue section, preprocessed. Exposes the interface `prompts.neighbourhood` expects."""
    name: str
    genes: list[str]
    types: list[str]
    source: str
    cell_names: np.ndarray
    ct: np.ndarray                 # int16 (n,) index into types
    sent: np.ndarray               # int16 (n, L_MAX)
    avg_sent: np.ndarray           # int16 (T, L_MAX)
    nbr_idx: np.ndarray            # int32 (n, k)
    nbr_dist: np.ndarray           # float32 (n, k) micrometres
    nbr_contact: np.ndarray        # bool (n, k)
    xy: np.ndarray = None          # float32 (n, 2) micrometres, kept so results can be mapped back
    normalized_input: bool = False
    seed_key: str = ""             # what the cell-sentence tie-break was seeded on
    type_names: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.type_names:
            self.type_names = [type_name(t) for t in self.types]
        self._index = {str(c): i for i, c in enumerate(self.cell_names)}

    # -- the interface prompts.neighbourhood uses -----------------------------------------
    @property
    def n(self) -> int:
        return len(self.ct)

    @property
    def k_max(self) -> int:
        return self.nbr_idx.shape[1]

    def gene_list(self, idx_row, L):
        return [self.genes[j] for j in idx_row[:L] if j >= 0]

    def cell_sentence(self, i, L):
        return self.gene_list(self.sent[i], L)

    def avg_sentence(self, t, L):
        return self.gene_list(self.avg_sent[t], L)

    # -- lookups ---------------------------------------------------------------------------
    def row(self, cell) -> int:
        """Row index of a cell, given its obs name or its position.

        A name always wins over a position, so a section whose cells are named "0", "1", ... still works;
        a digit string is read as a position only when no cell carries it as a name, which is what lets
        `--cell 0` mean "the first cell" on the command line.
        """
        if isinstance(cell, (int, np.integer)):
            i = int(cell)
        elif str(cell) in self._index:
            return self._index[str(cell)]
        elif str(cell).lstrip("-").isdigit():
            i = int(cell)
        else:
            raise KeyError(f"no cell named {cell!r} in section {self.name!r}")
        if not -self.n <= i < self.n:
            raise KeyError(f"cell index {i} is out of range for {self.n} cells in section {self.name!r}")
        return i % self.n

    def gene_index(self, gene) -> int:
        if isinstance(gene, (int, np.integer)):
            return int(gene)
        try:
            return self._gene_index[str(gene)]
        except AttributeError:
            self._gene_index = {g: i for i, g in enumerate(self.genes)}
            return self.gene_index(gene)
        except KeyError:
            raise KeyError(f"gene {gene!r} is not in this section's panel") from None

    def neighborhood(self, cell, k=10, L=50) -> dict:
        """The prompt input for one cell, as a dict (see cs2.prompts)."""
        from .prompts import neighbourhood
        if k > self.k_max:
            raise ValueError(f"this section stores {self.k_max} neighbours; asked for {k}")
        return neighbourhood(self, self.row(cell), k, L)

    def describe(self) -> str:
        nn1 = float(np.median(self.nbr_dist[:, 0]))
        return (f"section {self.name!r}: {self.n:,} cells, {len(self.genes)} genes, {len(self.types)} cell types, "
                f"source {self.source!r}, median nearest-neighbour distance {nn1:.1f} um, "
                f"{self.nbr_contact.mean():.0%} of stored neighbour pairs in contact")

    # -- building --------------------------------------------------------------------------
    @classmethod
    def from_anndata(cls, adata, *, name=None, cell_type_key="cell_type", organ=None,
                     spatial_key="spatial", layer=None, counts_are_raw=None,
                     k_max=K_MAX, L_max=L_MAX, seed_key=None, seed_salt=0):
        """Preprocess one section.

        cell_type_key   obs column with the cell-type annotation. Required (see the module docstring).
        organ           the tissue, written into the prompt as '<organ> tissue'. Taken from obs['organ']
                        or obs['tissue'] when present, else it must be given.
        spatial_key     obsm key with the (x, y) coordinates **in micrometres**. Falls back to
                        obs['x'], obs['y']. Pixel coordinates give wrong distances: convert them first.
        layer           read expression from adata.layers[layer] instead of adata.X.
        counts_are_raw  None: decide by looks_like_counts(X). True/False to override.
        seed_key        what the cell-sentence tie-break is seeded on. Genes with equal counts have no
                        intrinsic order, so one is drawn; the training cache keyed that draw on
                        "<dataset_id>|<sample_id>". Left as None, this is taken from obs['dataset_id']
                        and obs['sample_id'] when both are present - so a file carrying the training
                        pipeline's own ids reproduces the very sentences the model was trained on - and
                        otherwise from the section name.
        """
        import pandas as pd

        name = str(name if name is not None else (adata.uns.get("section_name") if hasattr(adata, "uns") else None)
                   or "section")
        if cell_type_key not in adata.obs:
            raise KeyError(
                f"obs[{cell_type_key!r}] not found. CS2 needs a cell-type annotation: neighbour types are "
                f"named in the prompt and the central cell is represented by its type's average expression. "
                f"Available obs columns: {list(adata.obs.columns)}")
        if organ is None:
            for key in ("organ", "tissue"):
                if key in adata.obs:
                    organ = str(adata.obs[key].astype(str).value_counts().index[0])
                    break
        if organ is None:
            raise ValueError("no organ/tissue given: pass organ='liver' (it becomes '<organ> tissue' in the prompt)")

        X = adata.layers[layer] if layer else adata.X
        X = sp.csr_matrix(X, dtype=np.float32)
        n, G = X.shape
        if n != adata.n_obs or G != adata.n_vars:
            raise ValueError(f"expression matrix is {X.shape}, expected {(adata.n_obs, adata.n_vars)}")
        raw = bool(counts_are_raw) if counts_are_raw is not None else looks_like_counts(X)

        # coordinates
        if spatial_key and spatial_key in getattr(adata, "obsm", {}):
            xy = np.asarray(adata.obsm[spatial_key], dtype=np.float64)[:, :2]
        elif {"x", "y"} <= set(adata.obs.columns):
            xy = adata.obs[["x", "y"]].to_numpy(dtype=np.float64)
        else:
            raise KeyError(f"no coordinates: expected obsm[{spatial_key!r}] or obs['x'], obs['y'] "
                           f"(in micrometres)")
        if not np.isfinite(xy).all():
            raise ValueError("spatial coordinates contain NaN or inf")

        ct_str = adata.obs[cell_type_key].astype(str).to_numpy()
        types = sorted(set(ct_str.tolist()))
        tmap = {t: i for i, t in enumerate(types)}
        ct = np.array([tmap[t] for t in ct_str], dtype=np.int16)

        # The type average comes from normalized expression. If the matrix is already normalized we must
        # not normalize it twice; if it holds raw counts we must, because that is how the labels the model
        # was trained on were defined.
        E = normalize_csr(X) if raw else sp.csr_matrix(X)
        avg = np.zeros((len(types), G), dtype=np.float32)
        for i in range(len(types)):
            rows = np.flatnonzero(ct == i)
            avg[i] = np.asarray(E[rows].mean(axis=0)).ravel()

        if seed_key is None:
            cols = adata.obs.columns
            if "dataset_id" in cols and "sample_id" in cols:
                d = str(adata.obs["dataset_id"].astype(str).iloc[0])
                s = str(adata.obs["sample_id"].astype(str).iloc[0])
                seed_key = f"{d}|{s}"                    # the training cache's key, character for character
            else:
                seed_key = name
        rng = np.random.default_rng(section_seed(seed_key, seed_salt))
        sent = cell_sentences(X, L_max, rng)          # ranking is the same for raw and normalized
        asent = avg_sentences(avg, L_max)
        nbr_idx, nbr_dist, nbr_contact = knn_and_contact(xy, k_max)

        return cls(name=name, genes=[str(g) for g in adata.var_names], types=types,
                   source=source_text(organ), cell_names=np.asarray(adata.obs_names, dtype=object),
                   ct=ct, sent=sent, avg_sent=asent, nbr_idx=nbr_idx, nbr_dist=nbr_dist,
                   nbr_contact=nbr_contact, xy=xy.astype(np.float32), normalized_input=not raw,
                   seed_key=str(seed_key))

    @classmethod
    def from_h5ad(cls, path, *, section_key=None, **kw):
        """Read an h5ad and preprocess it as ONE section.

        An h5ad holding several sections must be split first: neighbours and type averages are defined
        within a section, and mixing sections would invent neighbours across tissue. `sections_from_h5ad`
        does the split; `section_key` here is only accepted so that a single-section file with such a
        column is checked rather than silently merged.
        """
        import anndata as ad
        a = ad.read_h5ad(path)
        if section_key:
            vals = a.obs[section_key].astype(str).unique()
            if len(vals) > 1:
                raise ValueError(f"{path} holds {len(vals)} values of obs[{section_key!r}]; "
                                 f"use sections_from_h5ad() to handle them separately")
        kw.setdefault("name", os.path.splitext(os.path.basename(str(path)))[0])
        return cls.from_anndata(a, **kw)


def sections_from_h5ad(path, section_key=None, **kw):
    """Read an h5ad and preprocess each tissue section separately -> dict name -> Section.

    With no `section_key`, the first of `sample_id`, `section_id`, `section`, `slide_id`, `fov_name`,
    `library_id` present in obs is used; if none is, the file is treated as a single section.
    """
    import anndata as ad
    a = ad.read_h5ad(path)
    if section_key is None:
        for key in ("sample_id", "section_id", "section", "slide_id", "library_id"):
            if key in a.obs:
                section_key = key
                break
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    if section_key is None:
        return {stem: Section.from_anndata(a, name=stem, **kw)}
    out = {}
    for val in a.obs[section_key].astype(str).unique():
        sub = a[a.obs[section_key].astype(str) == val]
        out[str(val)] = Section.from_anndata(sub.copy(), name=str(val), **kw)
    return out
