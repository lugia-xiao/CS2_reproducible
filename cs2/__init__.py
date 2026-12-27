"""CS2 — ask a fine-tuned cell-sentence language model what a cell's spatial neighbourhood implies
about its gene expression.

    from cs2 import Section, Predictor
    sec  = Section.from_h5ad("section.h5ad", organ="liver")   # needs obs['cell_type'] and (x, y) in um
    pred = Predictor.load()                                   # fetches the weights on first use
    df   = pred.predict(sec, cells=["cell_17"], genes=["ALB", "CD74"])

The question, for one cell and one gene: **is this gene higher or lower in this cell than in the average
cell of its type in this section?** The prompt that is put to the model contains the neighbourhood — each
neighbour's ranked gene names, its distance, whether it touches the central cell, and its cell type — and
the cell type's average expression, but never the central cell's own expression. So the answer is an
inference from the surroundings, not a read-out of the measurement.

Read `logit_diff`, not `call`: see cs2.predictor for why the sign alone is poorly calibrated.
"""
from .section import Neighbor, Neighborhood, Section, sections_from_h5ad
from .predictor import Predictor, to_anndata
from . import checkpoint

__all__ = ["Section", "Neighborhood", "Neighbor", "sections_from_h5ad", "Predictor", "to_anndata",
           "checkpoint", "__version__"]
__version__ = "0.1.0"
