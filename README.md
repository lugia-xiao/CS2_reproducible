# CS2

*Anonymized copy for peer review: author names, affiliations, archive DOIs and repository URLs have been
removed. It is otherwise the code as it ran.*

Ask a fine-tuned cell-sentence language model what a cell's **spatial neighbourhood** implies about its
gene expression.

For one cell and one gene the question is: *is this gene higher or lower in this cell than in the average
cell of its type in this section?* What the model is given is the neighbourhood — each neighbour's ranked
gene names, its distance in micrometres, whether it touches the central cell, and its cell type — plus
the cell type's average expression. **The central cell's own expression is never in the prompt**, so the
answer is an inference from the surroundings rather than a read-out of the measurement.

This is the inference side, and it is self-contained: it needs only the checkpoint, which it downloads.
The pipeline that rebuilds the model from public data — downloads, preprocessing, label generation,
training and the attention/packing work that makes it affordable — is described in the paper and is not
part of this review copy.

The model was trained on 21 spatial-transcriptomics datasets, with 2 held out for validation and 5 for
test; the split is by dataset, so no study appears on both sides. 15.8 % of the training entries are
labelled `up` (13.6 % in validation, 12.6 % in test).

```bash
pip install -e .                       # or: pip install -r requirements.txt

python examples/fetch_demo_section.py demo_section.h5ad     # 1,173 real cells, ~360 kB
cs2 inspect --h5ad demo_section.h5ad                        # no model needed
cs2 predict --h5ad demo_section.h5ad --cells @cells.txt --genes CD3E,KRT14,COL1A1 --out preds.csv
```

The first `predict` downloads the weights (a 6.1 GB zip, unpacked into `~/.cache/cs2`; allow ~13 GB free
while it unpacks) and checks them against the MD5 pinned in `cs2/checkpoint.py`, so a truncated or
substituted download is caught rather than loaded. Already have the weights? Point at them with
`--checkpoint DIR` or `export CS2_CHECKPOINT=DIR`. To host them elsewhere, set `CS2_CHECKPOINT_URL`.

## Your data

One h5ad per tissue section, with:

| | |
|---|---|
| `X` | expression. Raw integer counts are detected and normalized the way the training data was (`normalize_total(1e4)` + `log1p`); already-normalized values are left alone. `--raw` / `--normalized` to override, `--layer` to read a layer. |
| `obs['cell_type']` | **required** — the cell-type annotation (`--cell_type_key` to rename). |
| `obsm['spatial']` | (x, y) **in micrometres**, or `obs['x']`, `obs['y']`. Pixels give wrong distances: convert first (CosMx 0.12028 µm/px, Xenium morphology 0.2125 µm/px, mm × 1000). |
| `obs['organ']` | the tissue, used as `"<organ> tissue"` in the prompt; or pass `--organ liver`. |
| `var_names` | gene symbols. |
| `obs['dataset_id']`, `obs['sample_id']` | optional. Genes with *equal* counts have no intrinsic order, so one is drawn at random; training seeded that draw on these two ids. Carry them and CS2 rebuilds a training section's sentences, type averages, neighbours and contact flags **exactly**. Without them the draw is seeded on the section name — a different arbitrary order among tied genes, which is all it changes. |

**Why cell types are required, and not clustered for you.** Neighbour types are named in the prompt, and
the central cell is represented by its type's average expression — that average *is* the baseline the
question is asked against. Feeding in cluster numbers would produce a fluent prompt and an answer about
a baseline that means nothing. If your data is unannotated, annotate it first.

**One section at a time.** Neighbours and type averages are defined within a section. A file holding
several needs `--section_key <obs column> --section <name>`, or `sections_from_h5ad()` in Python; merging
them would invent neighbours across different pieces of tissue.

## Reading the output

| column | meaning |
|---|---|
| `logit_diff` | logit(`" up"`) − logit(`" down"`). The model's evidence. |
| `p_up` | `sigmoid(logit_diff)` — a monotone rescaling, **not** a calibrated probability |
| `call` | `up` if `logit_diff > 0` else `down` |

**Use `logit_diff`, not `call`.** The model answers one of two words by construction — there is no
"unchanged" for it to pick — and only 15.8 % of the training entries were `up`, so the raw sign says
"up" far more often than it should. What held up on unseen datasets is the *ranking*: compare
`logit_diff` across cells within one section, one cell type and one gene, which is how the model is
scored, and it separates up from down with a pooled corrected AUROC of 0.818 on filtered labels; read the
sign as a verdict on one cell and you are using an uncalibrated threshold. Fix your own
threshold on positive controls.

`--out` takes `.csv`, `.parquet`, or `.h5ad` (cells × genes, with `logit_diff` and `p_up` as layers and
`obsm['spatial']` carried over so results can be plotted in place).

## Python

```python
from cs2 import Section, Predictor

sec  = Section.from_h5ad("demo_section.h5ad")
pred = Predictor.load()

df = pred.predict(sec, cells=["…|c_4_39_126"], genes=["KRT14", "CD3E"])

# the pair task: is a gene higher in cell A or cell B? (same cell type, same section)
df = pred.compare(sec, "…|c_4_39_126", "…|c_4_39_290", genes=["KRT14"])

# the exact text the model is given, for inspection
print(pred.direct_prompt(sec, "…|c_4_39_126", "KRT14"))
```

A neighbourhood can also be described directly, with no h5ad — for a cell you are imagining rather than
one you measured:

```python
from cs2 import Neighbor, Neighborhood

nb = Neighborhood(
    cell_type="Keratinocyte", organ="skin",
    type_average_genes=sec.avg_sentence(sec.types.index("Keratinocyte"), 50),
    neighbors=[Neighbor(12.4, True,  "T.cell", ["CD3E", "CD2", "TRBC2"]),
               Neighbor(18.1, False, "Keratinocyte")],          # same type: no sentence needed
)
pred.predict_neighborhood(nb, ["KRT14", "CXCL9"])
```

Take `type_average_genes` from a real section of the same tissue (`Section.avg_sentence`) and the
question stays the one the model was trained on. An arbitrary gene list will be answered, but against an
arbitrary baseline.

## How a question is asked

The prompt lists the central cell's 10 nearest neighbours in the section, then their cell sentences, then
the cell-type-average sentence, then one closing line naming the target gene. `cs2 prompt` prints it in
full. Both `k = 10` neighbours and `L = 50` genes per sentence are what the model was trained on, not
free parameters.

A cell sentence is that cell's gene names in order of **descending expression** — ranking raw counts and
ranking normalized values give the same order, so the normalization does not touch it. Where several
genes carry the same count there is no order to find, and one is drawn; see `obs['sample_id']` above.
`cs2/prompts.py` is a verbatim copy of the training code and is checked character by character, because
a reworded prompt is a different question asked of the same weights and would fail silently.

Asking about 1,000 genes of one cell is 1,000 questions that share one prompt. Rather than encode that
prompt 1,000 times, CS2 packs the prompt and all 1,000 closing lines into a **single sequence** with an
attention mask that lets each closing line see only its own prompt and itself. Measured on the demo
section:

| | tokens |
|---|---|
| one prompt | 2,383 (2,262–2,482 across cells) |
| one closing line | 9.1 per gene |
| one cell × 1,000 genes, packed | **11,638 — 11.6 per answer** |
| the same, one prompt per gene | 2,487,000 (**214× more**) |

This is not an approximation: each question is computed exactly as if it had been asked alone.
`tests/test_packing.py` checks that against separate forward passes, and the inference layout drops the
gold answer token too, which a causal model cannot miss.

## Speed and hardware

A CUDA GPU with ≥ 16 GB and bfloat16 is the intended target; the packed attention uses PyTorch
FlexAttention. On CPU it falls back to a dense attention mask: correct, and fine for a handful of cells,
but a 2.6 B model on a CPU is slow and the mask is quadratic in the packed length — keep `--token_cap`
small (the default there is 8,192). Set `C2S_BLOCK_SIZE=256,128` on Blackwell to use the
FlashAttention-4 backend.

Rough GPU cost: a cell's whole 1,000-gene panel is ~12k tokens, so a 1,173-cell section × 1,000 genes is
~14 M tokens. Narrow the genes you actually care about and it drops in proportion — the prompt is shared,
so 10 genes cost 2,470 tokens and 1,000 cost 11,638.

## What this model is and is not

* It was trained on **imaging-based** spatial transcriptomics (MERFISH/MERSCOPE, Xenium, CosMx) of human
  tissue, with panels of a few hundred to a few thousand genes. Whole-transcriptome, non-human or
  sequencing-based (Visium, Slide-seq) data is outside what it saw. Visium especially: a spot is not a
  cell.
* The labels it learned were produced by a spatial model (GITIII), not by an experiment. It predicts
  *that pipeline's notion* of up and down — a statistical deviation from a cell-type average, filtered
  for reproducibility — not a validated biological fact about any one cell.
* Zero-shot over five held-out datasets, pooled: corrected AUROC 0.818 ± 0.001 against filtered labels
  and 0.574 ± 0.001 against raw expression deviations, scoring cells only within a
  (section, cell type, gene) group. Per study the filtered score runs from 0.698 to 0.853, and it varies
  a great deal by cell type and by gene. The filtered score describes a selected subset of entries, so
  the two numbers are not two measurements of the same thing.
* It answers about a gene it has never seen in a panel, because a gene is just a word in the prompt. The
  answer will be fluent. Treat anything far from the training panels with suspicion.
* The demo section is in the training set — fine for seeing how it works, no use for judging accuracy.
  For a held-out read, use a section from one of the five test datasets
  (`10x_Ovarian_XeniumPrime5K`, `Bruker_NSCLC_CosMx`, `GSE250346_IPF_Lung_Xenium`,
  `GSE283625_Jpouch_CosMx`, `Liver_MERFISH_Dryad`), or your own data.

## Tests

```bash
python tests/run_tests.py          # no pytest required
pytest tests/                      # also works
```

37 tests covering the prompt wording character by character, preprocessing, the packing and its masks,
and the whole path end to end against a reference computation. They use a small randomly initialized
model, so they need no checkpoint and no GPU; the 8 that need a tokenizer skip without one (set
`CS2_TOKENIZER` or `CS2_CHECKPOINT` to a local copy to run them offline).

## Licence

The code is MIT-licensed; the licence file itself is left out of this review copy. **The weights are not
MIT**, and they are distributed separately under CC-BY-4.0. They are a fine-tune of
[`vandijklab/C2S-Scale-Gemma-2-2B`](https://huggingface.co/vandijklab/C2S-Scale-Gemma-2-2B) (CC-BY-4.0),
itself derived from Gemma-2, so they are distributed under CC-BY-4.0 *and* as a Model Derivative under the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms) — those terms and the Gemma Prohibited Use Policy
carry forward to you and to anyone you pass the weights to. The labels behind them come from datasets with
their own licences, at least one non-commercial, so check those terms before putting anything built from
these weights to commercial use. If you redistribute the weights, pass the Gemma terms along, keep the
CC-BY-4.0 attribution to the base model, and state that the base model was modified.

The demo section is from GEO
[GSE337336](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE337336) under that study's terms.
