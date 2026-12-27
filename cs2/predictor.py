"""The thing you call: build prompts, run the model, return one number per (cell, gene).

    from cs2 import Predictor, Section
    sec  = Section.from_h5ad("my_section.h5ad", organ="liver")
    pred = Predictor.load()                                  # downloads the weights on first use
    df   = pred.predict(sec, cells=["cell_17"], genes=["ALB", "CD74"])

`df` has one row per (cell, gene) with:

| column | meaning |
|---|---|
| `logit_diff` | logit(" up") - logit(" down"). The model's evidence, before any threshold. |
| `p_up` | sigmoid(logit_diff). A monotone rescaling, not a calibrated probability. |
| `call` | "up" if logit_diff > 0 else "down" |

**Read `logit_diff`, not `call`.** The model answers one of two words by construction: there is no
"unchanged" to choose, and 15.8 % of the entries it was trained on were `up`, so the sign alone predicts
"up" more often than it occurs. Rank cells by `logit_diff` within one section, one cell type and one gene
and the ranking is informative (pooled corrected AUROC 0.818 on filtered labels over five held-out
datasets); take the sign as a verdict on a single cell and it is poorly calibrated. The threshold that
suits your question has to come from your own positive controls.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np

from . import checkpoint as ckpt_mod
from .model import Scorer, load_model
from .packing import KEY_MULT, estimate_tokens, group_into_microbatches, pack
from .prompts import DIRECT_CUE_HEAD, PAIR_CUE_HEAD, cue_tail, direct_prefix, pair_prefix
from .section import Neighborhood, Section

# The training configuration. k and L are not free parameters: the model saw 10 neighbours and 50 genes
# per sentence, and an ablation that removed neighbours or their sentences cost accuracy, so changing
# these changes the question the weights were trained to answer.
K = 10
L = 50
GENE_CAP = 8192              # answers sharing one prompt; also the ex_key multiplier
TOKEN_CAP = {"cuda": 250_000, "cpu": 8_192}


def _tty() -> bool:
    """True on a terminal. Carriage-return progress is unreadable in a log file."""
    try:
        return sys.stdout.isatty()
    except Exception:                                            # noqa: BLE001 - a closed stdout
        return False


@dataclass
class _Group:
    """One prompt, the genes asked of it, and the token ids of their closing lines."""
    prefix_ids: list
    cue_ids: list             # one token-id list per gene, same order as gene_ids
    gene_ids: list            # indices into the section's panel (or into the caller's gene list)
    cell: int
    partner: int = -1

    @property
    def n(self) -> int:
        return len(self.cue_ids)


class Predictor:
    """A loaded checkpoint plus its tokenizer."""

    def __init__(self, lm, tokenizer, backend, device, checkpoint_path=None):
        up = tokenizer(" up", add_special_tokens=False).input_ids
        down = tokenizer(" down", add_special_tokens=False).input_ids
        if len(up) != 1 or len(down) != 1:
            raise ValueError(f"' up' and ' down' must be single tokens for this model; got {up}, {down}")
        self.tok = tokenizer
        self.scorer = Scorer(lm, up[0], down[0], backend=backend, device=device)
        self.device = device
        self.backend = backend
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self._cue_cache: dict[str, list] = {}

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, checkpoint=None, *, tokenizer=None, device=None, dtype=None, backend=None,
             download=True):
        """Load a checkpoint. With no arguments: $CS2_CHECKPOINT, else the download cache, else fetch."""
        path = ckpt_mod.resolve(checkpoint, download=download)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tokenizer or path))
        lm, backend, device = load_model(str(path), device=device, dtype=dtype, backend=backend)
        return cls(lm, tok, backend, device, checkpoint_path=path)

    # ---------------------------------------------------------------- prompt text
    def direct_prompt(self, section: Section, cell, gene, k=K, l=L) -> str:
        """The exact text the model is given for one (cell, gene). Useful for inspection."""
        nb = section.neighborhood(cell, k=k, L=l)
        g = section.genes[section.gene_index(gene)]
        return direct_prefix(nb) + DIRECT_CUE_HEAD + cue_tail(g)

    def pair_prompt(self, section: Section, cell_a, cell_b, gene, k=K, l=L) -> str:
        nb_a, nb_b = section.neighborhood(cell_a, k=k, L=l), section.neighborhood(cell_b, k=k, L=l)
        if nb_a["ct_name"] != nb_b["ct_name"]:
            raise ValueError(f"the pair task compares two cells of the SAME type; got {nb_a['ct_name']!r} "
                             f"and {nb_b['ct_name']!r}")
        g = section.genes[section.gene_index(gene)]
        return pair_prefix(nb_a, nb_b) + PAIR_CUE_HEAD + cue_tail(g)

    def _cue_ids(self, gene: str) -> list:
        if gene not in self._cue_cache:
            self._cue_cache[gene] = self.tok(cue_tail(gene), add_special_tokens=False).input_ids
        return self._cue_cache[gene]

    # ---------------------------------------------------------------- scoring
    def _run(self, groups: list[_Group], token_cap, progress, label):
        """Score a list of groups; returns a flat array of logit differences in group order."""
        sizes = [estimate_tokens(len(g.prefix_ids), g.n) for g in groups]
        mbs = group_into_microbatches(sizes, token_cap)
        out = np.full(sum(g.n for g in groups), np.nan, dtype=np.float32)
        offset = np.cumsum([0] + [g.n for g in groups])
        t0, done, tokens = time.time(), 0, 0
        for m, idx in enumerate(mbs):
            packed = pack([(groups[j].prefix_ids, groups[j].cue_ids) for j in idx],
                          self.tok.pad_token_id, "geo16" if self.backend == "flex" else 0)
            diff = self.scorer.score(packed)
            assert len(diff) == packed["n_examples"]
            at = 0
            for j in idx:
                out[offset[j]:offset[j] + groups[j].n] = diff[at:at + groups[j].n]
                at += groups[j].n
            done += len(idx)
            tokens += packed["n_tokens"]
            if progress:
                el = time.time() - t0
                line = (f"  {label}: micro-batch {m + 1}/{len(mbs)}, {done}/{len(groups)} prompts, "
                        f"{tokens / max(el, 1e-9):,.0f} tok/s")
                if _tty():
                    print("\r" + line, end="", flush=True)      # overwrite in place on a terminal
                elif m + 1 == len(mbs) or (m + 1) % 20 == 0:     # one line now and then in a log file
                    print(line, flush=True)
        if progress and _tty():
            print()
        assert not np.isnan(out).any(), "some answers were not scored"
        return out

    # ---------------------------------------------------------------- public API
    def predict(self, section: Section, cells=None, genes=None, *, k=K, l=L, token_cap=None,
                gene_cap=GENE_CAP, progress=True):
        """Score (cell, gene) pairs of one section.

        cells   obs names or row indices; None means every cell of the section.
        genes   gene names or indices; None means the section's whole panel.
        Returns a pandas DataFrame with cell, cell_type, gene, logit_diff, p_up, call.
        """
        import pandas as pd
        rows = (np.arange(section.n) if cells is None
                else np.asarray([section.row(c) for c in np.atleast_1d(cells)], dtype=np.int64))
        gidx = (np.arange(len(section.genes)) if genes is None
                else np.asarray([section.gene_index(g) for g in np.atleast_1d(genes)], dtype=np.int64))
        if len(rows) == 0 or len(gidx) == 0:
            return pd.DataFrame(columns=["cell", "cell_type", "gene", "logit_diff", "p_up", "call"])
        cap = token_cap or TOKEN_CAP.get(self.device.type, 160_000)

        groups = []
        for i in rows:
            nb = section.neighborhood(int(i), k=k, L=l)
            prefix_ids = self.tok(direct_prefix(nb) + DIRECT_CUE_HEAD).input_ids
            for c0 in range(0, len(gidx), gene_cap):
                chunk = gidx[c0:c0 + gene_cap]
                groups.append(_Group(prefix_ids=prefix_ids,
                                     cue_ids=[self._cue_ids(section.genes[x]) for x in chunk],
                                     gene_ids=[int(x) for x in chunk], cell=int(i)))
        diff = self._run(groups, cap, progress, f"{len(rows):,} cells x {len(gidx):,} genes")

        cell_col, gene_col = [], []
        for g in groups:
            cell_col += [g.cell] * g.n
            gene_col += g.gene_ids
        cell_col = np.asarray(cell_col)
        df = pd.DataFrame(dict(
            cell=[str(section.cell_names[c]) for c in cell_col],
            cell_type=[section.types[int(section.ct[c])] for c in cell_col],
            gene=[section.genes[j] for j in gene_col],
            logit_diff=diff.astype(np.float32)))
        df["p_up"] = 1.0 / (1.0 + np.exp(-df["logit_diff"].to_numpy(dtype=np.float64)))
        df["call"] = np.where(df["logit_diff"].to_numpy() > 0, "up", "down")
        return df

    def predict_neighborhood(self, nb: Neighborhood | dict, genes, *, k=K, l=L, progress=False):
        """Score genes for a neighbourhood you built yourself (no h5ad involved).

        `genes` are gene symbols; they do not have to appear anywhere in the neighbourhood - asking about
        a gene the neighbours do not express is a normal question.
        """
        import pandas as pd
        d = nb.to_dict(k=k, L=l) if isinstance(nb, Neighborhood) else nb
        genes = [str(g) for g in np.atleast_1d(genes)]
        prefix_ids = self.tok(direct_prefix(d) + DIRECT_CUE_HEAD).input_ids
        g = _Group(prefix_ids=prefix_ids, cue_ids=[self._cue_ids(x) for x in genes],
                   gene_ids=list(range(len(genes))), cell=-1)
        cap = TOKEN_CAP.get(self.device.type, 160_000)
        diff = self._run([g], cap, progress, "1 neighbourhood")
        df = pd.DataFrame(dict(cell_type=d["ct_name"], gene=genes, logit_diff=diff.astype(np.float32)))
        df["p_up"] = 1.0 / (1.0 + np.exp(-df["logit_diff"].to_numpy(dtype=np.float64)))
        df["call"] = np.where(df["logit_diff"].to_numpy() > 0, "up", "down")
        return df

    def compare(self, section: Section, cell_a, cell_b, genes=None, *, k=K, l=L, both_orders=True,
                progress=False):
        """The pair task: is a gene higher in cell A than in cell B? Both must be of the same cell type.

        With both_orders (the default) each gene is asked twice, A-vs-B and B-vs-A, and the reported
        score is the average evidence for "higher in A", (d_AB - d_BA) / 2. The model is not symmetric,
        so this removes the position bias; `logit_diff_ab` and `logit_diff_ba` are kept for inspection.
        """
        import pandas as pd
        ra, rb = section.row(cell_a), section.row(cell_b)
        if section.ct[ra] != section.ct[rb]:
            raise ValueError(f"the pair task compares two cells of the same type; "
                             f"{cell_a} is {section.types[int(section.ct[ra])]!r} and "
                             f"{cell_b} is {section.types[int(section.ct[rb])]!r}")
        gidx = (np.arange(len(section.genes)) if genes is None
                else np.asarray([section.gene_index(g) for g in np.atleast_1d(genes)], dtype=np.int64))
        nb_a, nb_b = section.neighborhood(ra, k=k, L=l), section.neighborhood(rb, k=k, L=l)
        cap = TOKEN_CAP.get(self.device.type, 160_000)

        cues = [self._cue_ids(section.genes[x]) for x in gidx]

        def one(first, second):
            prefix_ids = self.tok(pair_prefix(first, second) + PAIR_CUE_HEAD).input_ids
            g = _Group(prefix_ids=prefix_ids, cue_ids=cues, gene_ids=[int(x) for x in gidx],
                       cell=ra, partner=rb)
            return self._run([g], cap, progress, "pair")

        ab = one(nb_a, nb_b)
        df = pd.DataFrame(dict(cell_a=str(section.cell_names[ra]), cell_b=str(section.cell_names[rb]),
                               cell_type=section.types[int(section.ct[ra])],
                               gene=[section.genes[j] for j in gidx], logit_diff_ab=ab.astype(np.float32)))
        if both_orders:
            ba = one(nb_b, nb_a)
            df["logit_diff_ba"] = ba.astype(np.float32)
            df["logit_diff"] = ((ab - ba) / 2.0).astype(np.float32)
        else:
            df["logit_diff"] = ab.astype(np.float32)
        df["p_higher_in_a"] = 1.0 / (1.0 + np.exp(-df["logit_diff"].to_numpy(dtype=np.float64)))
        df["call"] = np.where(df["logit_diff"].to_numpy() > 0, "higher in A", "higher in B")
        return df


def to_anndata(df, section: Section):
    """Turn a `predict` result into a cells x genes AnnData with logit_diff and p_up as layers."""
    import anndata as ad
    import pandas as pd
    cells = pd.unique(df["cell"])
    genes = pd.unique(df["gene"])
    ci = {c: i for i, c in enumerate(cells)}
    gi = {g: i for i, g in enumerate(genes)}
    M = np.full((len(cells), len(genes)), np.nan, dtype=np.float32)
    M[df["cell"].map(ci).to_numpy(), df["gene"].map(gi).to_numpy()] = df["logit_diff"].to_numpy()
    rows = [section.row(c) for c in cells]
    obs = pd.DataFrame(index=pd.Index(cells, name=None))
    obs["cell_type"] = [section.types[int(section.ct[r])] for r in rows]
    a = ad.AnnData(X=M, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name=None)))
    if section.xy is not None:
        a.obsm["spatial"] = np.asarray(section.xy)[rows]      # so a result can be plotted in place
    a.layers["logit_diff"] = M
    a.layers["p_up"] = (1.0 / (1.0 + np.exp(-M.astype(np.float64)))).astype(np.float32)
    a.uns["cs2"] = dict(section=section.name, source=section.source, k=K, L=L,
                        note="X and layers['logit_diff'] are logit(' up') - logit(' down'); "
                             "NaN means the pair was not asked")
    return a
