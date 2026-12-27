"""Command-line interface: `cs2 <command>` (or `python -m cs2 <command>`).

    cs2 fetch                                      download the weights
    cs2 inspect   --h5ad S.h5ad --organ liver      check an h5ad and print what CS2 reads from it
    cs2 prompt    --h5ad S.h5ad --cell C --gene G  print the exact prompt for one question
    cs2 predict   --h5ad S.h5ad --genes A,B,C --out preds.csv
    cs2 compare   --h5ad S.h5ad --cell-a A --cell-b B --genes G

`inspect` and `prompt` need no checkpoint, so they are the cheap way to confirm that a file is read the
way you expect before spending GPU time on it.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def _add_input_args(p, with_organ=True):
    p.add_argument("--h5ad", required=True, help="an h5ad holding ONE tissue section")
    p.add_argument("--cell_type_key", default="cell_type", help="obs column with the cell types")
    p.add_argument("--spatial_key", default="spatial", help="obsm key with (x, y) in micrometres")
    p.add_argument("--layer", default=None, help="read expression from this layer instead of X")
    p.add_argument("--section_key", default=None,
                   help="obs column naming the section; with it, --section picks one")
    p.add_argument("--section", default=None, help="which section to use (with --section_key)")
    p.add_argument("--raw", dest="counts_are_raw", action="store_true", default=None,
                   help="X holds raw counts (default: decided by max(X) > 20)")
    p.add_argument("--normalized", dest="counts_are_raw", action="store_false",
                   help="X is already normalize_total + log1p")
    if with_organ:
        p.add_argument("--organ", default=None,
                       help="the tissue, e.g. 'liver'; written into the prompt as '<organ> tissue'. "
                            "Taken from obs['organ'] or obs['tissue'] when present")


def _add_model_args(p):
    p.add_argument("--checkpoint", default=None, help="checkpoint directory (default: $CS2_CHECKPOINT, "
                                                      "then the download cache, then fetch)")
    p.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda when available)")
    p.add_argument("--backend", default=None, choices=["flex", "eager"],
                   help="attention backend (default: flex on cuda, eager on cpu)")
    p.add_argument("--token_cap", type=int, default=None, help="tokens per forward pass")
    p.add_argument("--no_download", action="store_true", help="never fetch weights; fail instead")
    p.add_argument("--quiet", action="store_true", help="no progress output")


def _genes(arg, section):
    if arg in (None, "", "all"):
        return None
    if arg.startswith("@"):
        with open(arg[1:]) as f:
            names = [x.strip() for x in f if x.strip()]
    else:
        names = [x.strip() for x in arg.split(",") if x.strip()]
    missing = [g for g in names if g not in set(section.genes)]
    if missing:
        raise SystemExit(f"not in this panel: {', '.join(missing[:10])}"
                         f"{' ...' if len(missing) > 10 else ''}")
    return names


def _cells(arg, section):
    if arg in (None, "", "all"):
        return None
    if arg.startswith("@"):
        with open(arg[1:]) as f:
            return [x.strip() for x in f if x.strip()]
    if ":" in arg and "," not in arg:                      # obs_column:value
        key, _, val = arg.partition(":")
        raise SystemExit(f"selecting cells by obs[{key!r}] == {val!r} is not supported here; "
                         "pass the names with --cells @file.txt")
    return [x.strip() for x in arg.split(",") if x.strip()]


def _load_section(a):
    from .section import Section, sections_from_h5ad
    kw = dict(cell_type_key=a.cell_type_key, spatial_key=a.spatial_key, layer=a.layer,
              counts_are_raw=a.counts_are_raw)
    if hasattr(a, "organ"):
        kw["organ"] = a.organ
    if a.section_key:
        secs = sections_from_h5ad(a.h5ad, section_key=a.section_key, **kw)
        if a.section:
            if a.section not in secs:
                raise SystemExit(f"--section {a.section!r} not found; this file has: "
                                 f"{', '.join(sorted(secs)[:20])}")
            return secs[a.section]
        if len(secs) > 1:
            raise SystemExit(f"{a.h5ad} holds {len(secs)} sections; pick one with "
                             f"--section (choices: {', '.join(sorted(secs)[:20])})")
        return next(iter(secs.values()))
    return Section.from_h5ad(a.h5ad, **kw)


def _predictor(a):
    from .predictor import Predictor
    return Predictor.load(a.checkpoint, device=a.device, backend=a.backend,
                          download=not a.no_download)


def _write(df, out):
    if out in (None, "-"):
        import pandas as pd
        with pd.option_context("display.max_rows", 50, "display.width", 200):
            print(df.to_string(index=False))
        return
    if str(out).endswith(".h5ad"):
        raise SystemExit("--out *.h5ad is handled by the caller")        # set up in cmd_predict
    (df.to_parquet if str(out).endswith(".parquet") else df.to_csv)(out, index=False)
    print(f"wrote {len(df):,} rows to {out}")


# ------------------------------------------------------------------ commands
def cmd_fetch(a):
    from . import checkpoint
    checkpoint.fetch(a.dir, a.record)
    return 0


def cmd_inspect(a):
    sec = _load_section(a)
    print(sec.describe())
    import collections
    counts = collections.Counter(sec.types[int(t)] for t in sec.ct)
    print(f"\ninput was read as {'normalized' if sec.normalized_input else 'raw counts'}")
    print(f"\n{'cell type':<40} {'cells':>9}  {'share':>6}")
    for t, n in counts.most_common():
        print(f"{t[:40]:<40} {n:>9,}  {n / sec.n:>5.1%}")
    print(f"\nfirst cell, as the prompt will see it:")
    nb = sec.neighborhood(0, k=10, L=50)
    print(f"  central cell type : {nb['ct_name']}")
    print(f"  source            : {nb['source']}")
    print(f"  type average      : {' '.join(nb['avg'][:12])} ...")
    for j, (d, c, same, tn, genes) in enumerate(nb["nbrs"], 1):
        what = "same type as central" if same else " ".join((genes or [])[:8]) + " ..."
        print(f"  neighbour {j:<2} {d:>6.1f} um {'contact   ' if c else 'no contact'} {tn[:22]:<22} {what}")
    return 0


def cmd_prompt(a):
    sec = _load_section(a)
    from .prompts import DIRECT_CUE_HEAD, cue_tail, direct_prefix
    nb = sec.neighborhood(a.cell, k=a.k, L=a.l)
    gene = sec.genes[sec.gene_index(a.gene)]
    text = direct_prefix(nb) + DIRECT_CUE_HEAD + cue_tail(gene)
    print(text)
    print(f"\n--- {len(text)} characters; the answer is ' up' or ' down'", file=sys.stderr)
    return 0


def cmd_predict(a):
    sec = _load_section(a)
    genes = _genes(a.genes, sec)
    cells = _cells(a.cells, sec)
    n_cells = sec.n if cells is None else len(cells)
    n_genes = len(sec.genes) if genes is None else len(genes)
    if not a.quiet:
        print(f"{sec.describe()}\n{n_cells:,} cells x {n_genes:,} genes = {n_cells * n_genes:,} questions")
    pred = _predictor(a)
    df = pred.predict(sec, cells=cells, genes=genes, token_cap=a.token_cap, progress=not a.quiet)
    if a.out and str(a.out).endswith(".h5ad"):
        from .predictor import to_anndata
        ad = to_anndata(df, sec)
        ad.uns["cs2"]["checkpoint"] = pred.checkpoint_path or ""
        ad.write_h5ad(a.out)
        print(f"wrote {ad.shape[0]} cells x {ad.shape[1]} genes to {a.out}")
    else:
        _write(df, a.out)
    return 0


def cmd_compare(a):
    sec = _load_section(a)
    genes = _genes(a.genes, sec)
    pred = _predictor(a)
    df = pred.compare(sec, a.cell_a, a.cell_b, genes=genes, both_orders=not a.one_order,
                      progress=not a.quiet)
    _write(df, a.out)
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="cs2", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download the model weights")
    f.add_argument("--record", default=None, help="Zenodo record id (default: the published record)")
    f.add_argument("--dir", default=None, help="where to put them (default: the cache directory)")
    f.set_defaults(func=cmd_fetch)

    i = sub.add_parser("inspect", help="check an h5ad and show what CS2 reads from it (no model needed)")
    _add_input_args(i)
    i.set_defaults(func=cmd_inspect)

    q = sub.add_parser("prompt", help="print the exact prompt for one (cell, gene) (no model needed)")
    _add_input_args(q)
    q.add_argument("--cell", required=True, help="obs name or row index of the central cell")
    q.add_argument("--gene", required=True)
    q.add_argument("-k", type=int, default=10, help="neighbours (the model was trained with 10)")
    q.add_argument("-l", type=int, default=50, help="genes per sentence (trained with 50)")
    q.set_defaults(func=cmd_prompt)

    r = sub.add_parser("predict", help="score (cell, gene) pairs")
    _add_input_args(r)
    _add_model_args(r)
    r.add_argument("--cells", default="all", help="comma-separated obs names, @file.txt, or 'all'")
    r.add_argument("--genes", default="all", help="comma-separated symbols, @file.txt, or 'all'")
    r.add_argument("--out", default=None, help="output .csv, .parquet or .h5ad (default: print)")
    r.set_defaults(func=cmd_predict)

    c = sub.add_parser("compare", help="the pair task: is a gene higher in cell A or cell B?")
    _add_input_args(c)
    _add_model_args(c)
    c.add_argument("--cell_a", "--cell-a", dest="cell_a", required=True)
    c.add_argument("--cell_b", "--cell-b", dest="cell_b", required=True)
    c.add_argument("--genes", default="all")
    c.add_argument("--one_order", action="store_true",
                   help="ask A-vs-B only, instead of averaging both orders")
    c.add_argument("--out", default=None)
    c.set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    np.set_printoptions(suppress=True)
    try:
        return a.func(a)
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
