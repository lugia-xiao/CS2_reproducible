"""The whole path, end to end: h5ad -> Section -> prompt -> tokenizer -> packing -> scores -> DataFrame.

These tests need a tokenizer. They use the one in `$CS2_CHECKPOINT` or `$CS2_TOKENIZER` if either is
set, otherwise they download `vandijklab/C2S-Scale-Gemma-2-2B`'s; with no tokenizer available they skip.
The *weights* are a small randomly initialized Gemma-2, not the real checkpoint: these check that the
plumbing is right, and a random model is enough for that - the numbers are meaningless, which is exactly
why they can be compared against a reference computation without a GPU.

`test_scores_match_separate_forwards` is the one that matters: the DataFrame the user gets must hold the
same numbers as asking each question on its own.
"""
import os
import pathlib
import sys
import tempfile

import numpy as np
import torch

from cs2.predictor import Predictor
from cs2.section import Section

BASE_MODEL = "vandijklab/C2S-Scale-Gemma-2-2B"


def _skip(reason):
    import run_tests
    run_tests.skip(reason)


def _tokenizer():
    from transformers import AutoTokenizer
    src = os.environ.get("CS2_TOKENIZER") or os.environ.get("CS2_CHECKPOINT")
    if not src:
        if os.environ.get("CS2_OFFLINE_TESTS") or os.environ.get("HF_HUB_OFFLINE"):
            _skip("no tokenizer: set CS2_TOKENIZER or CS2_CHECKPOINT")
        src = BASE_MODEL
    try:
        return AutoTokenizer.from_pretrained(src)
    except Exception as e:                                               # noqa: BLE001
        _skip(f"could not load a tokenizer from {src}: {e}")


def _tiny_predictor(tok):
    from transformers import Gemma2Config, Gemma2ForCausalLM
    cfg = Gemma2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=64,
                       attn_logit_softcapping=50.0, final_logit_softcapping=30.0,
                       max_position_embeddings=8192, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    lm = Gemma2ForCausalLM(cfg)
    lm.config._attn_implementation = "eager"
    lm.eval()
    return Predictor(lm, tok, backend="eager", device=torch.device("cpu"))


def _toy_section(n_side=8):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))
    import make_toy_section
    path = os.path.join(tempfile.mkdtemp(), "toy.h5ad")
    make_toy_section.make(path, n_side=n_side)
    return Section.from_h5ad(path, organ="liver")


def test_up_and_down_are_single_tokens():
    tok = _tokenizer()
    assert len(tok(" up", add_special_tokens=False).input_ids) == 1
    assert len(tok(" down", add_special_tokens=False).input_ids) == 1


def test_predict_returns_one_row_per_question():
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    genes = ["ALB", "CD74", "PECAM1"]
    cells = [str(sec.cell_names[i]) for i in (0, 5)]
    df = pred.predict(sec, cells=cells, genes=genes, progress=False)
    assert len(df) == len(cells) * len(genes)
    assert list(df.columns) == ["cell", "cell_type", "gene", "logit_diff", "p_up", "call"]
    assert set(df["gene"]) == set(genes)
    assert set(df["cell"]) == set(cells)
    assert np.isfinite(df["logit_diff"]).all()
    assert ((df["p_up"] > 0) & (df["p_up"] < 1)).all()
    assert set(df["call"]) <= {"up", "down"}
    # p_up is a monotone restatement of logit_diff, not independent information
    assert (df.sort_values("logit_diff")["p_up"].is_monotonic_increasing)
    # the cell type comes from the section, not from the model
    for c, t in zip(df["cell"], df["cell_type"]):
        assert t == sec.types[int(sec.ct[sec.row(c)])]


def test_scores_match_separate_forwards():
    """The packed DataFrame equals one forward pass per (cell, gene)."""
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    genes = ["ALB", "CD74", "PECAM1", "ACTB"]
    cells = [str(sec.cell_names[i]) for i in (0, 3, 11)]
    df = pred.predict(sec, cells=cells, genes=genes, progress=False)

    want = {}
    cap = pred.scorer.cap
    head = pred.scorer.head.float()
    with torch.no_grad():
        for c in cells:
            for g in genes:
                ids = torch.as_tensor(tok(pred.direct_prompt(sec, c, g)).input_ids)[None]
                h = pred.scorer.lm.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
                z = h.float() @ head.T
                if cap:
                    z = torch.tanh(z / cap) * cap
                want[(c, g)] = float(z[0] - z[1])
    got = {(r.cell, r.gene): float(r.logit_diff) for r in df.itertuples()}
    assert set(got) == set(want)
    err = max(abs(got[k] - want[k]) for k in want)
    spread = max(want.values()) - min(want.values())
    assert err < 1e-4, f"packed scores differ from separate forwards by up to {err:.3g} (spread {spread:.3g})"


def test_one_prompt_serves_many_genes():
    """Asking 40 genes of one cell must cost one prompt, not 40."""
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    genes = sec.genes[:40]
    one = len(tok(pred.direct_prompt(sec, 0, genes[0])).input_ids)
    df = pred.predict(sec, cells=[str(sec.cell_names[0])], genes=genes, progress=False)
    assert len(df) == 40
    # what the packed sequence actually costs, against the naive cost of 40 whole prompts
    from cs2.packing import pack
    from cs2.prompts import DIRECT_CUE_HEAD, direct_prefix
    prefix = tok(direct_prefix(sec.neighborhood(0, k=10, L=50)) + DIRECT_CUE_HEAD).input_ids
    mb = pack([(prefix, [pred._cue_ids(g) for g in genes])], tok.pad_token_id, 0)
    assert mb["n_examples"] == 40
    assert mb["n_tokens"] < 2 * one, "packing 40 genes should cost about one prompt, not two"
    per_answer = mb["n_tokens"] / 40
    assert per_answer < one / 10, f"{per_answer:.0f} tokens per answer vs {one} for a whole prompt"


def test_predict_neighborhood_without_an_h5ad():
    tok = _tokenizer()
    pred = _tiny_predictor(tok)
    from cs2.section import Neighbor, Neighborhood
    nb = Neighborhood(cell_type="Portal Hep", organ="liver",
                      type_average_genes=["ALB", "APOA1", "SERPINA1", "TF", "HP"],
                      neighbors=[Neighbor(12.4, True, "Kupffer cell", ["CD74", "C1QA", "LYZ"]),
                                 Neighbor(18.1, False, "Portal Hep")])
    df = pred.predict_neighborhood(nb, ["ALB", "MKI67"])
    assert len(df) == 2
    assert list(df["gene"]) == ["ALB", "MKI67"]
    assert np.isfinite(df["logit_diff"]).all()
    assert (df["cell_type"] == "Portal Hep").all()


def test_compare_is_antisymmetric_by_construction():
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    hep = [i for i in range(sec.n) if sec.types[int(sec.ct[i])] == "Hepatocyte"][:2]
    a, b = (str(sec.cell_names[i]) for i in hep)
    ab = pred.compare(sec, a, b, genes=["ALB", "CD74"])
    ba = pred.compare(sec, b, a, genes=["ALB", "CD74"])
    assert np.allclose(ab["logit_diff"], -ba["logit_diff"], atol=1e-4), \
        "averaging both orders must give a score that flips sign when the cells are swapped"
    assert set(ab["call"]) <= {"higher in A", "higher in B"}


def test_compare_refuses_two_different_cell_types():
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    hep = next(i for i in range(sec.n) if sec.types[int(sec.ct[i])] == "Hepatocyte")
    kup = next(i for i in range(sec.n) if sec.types[int(sec.ct[i])] == "Kupffer cell")
    try:
        pred.compare(sec, str(sec.cell_names[hep]), str(sec.cell_names[kup]), genes=["ALB"])
    except ValueError as e:
        assert "same type" in str(e)
    else:
        raise AssertionError("comparing two cell types must raise: the pair task is within one type")


def test_to_anndata_round_trip():
    tok = _tokenizer()
    sec = _toy_section()
    pred = _tiny_predictor(tok)
    from cs2.predictor import to_anndata
    cells = [str(sec.cell_names[i]) for i in (0, 1)]
    df = pred.predict(sec, cells=cells, genes=["ALB", "CD74"], progress=False)
    a = to_anndata(df, sec)
    assert a.shape == (2, 2)
    assert list(a.obs_names) == cells
    assert np.isfinite(a.layers["logit_diff"]).all()
    for r in df.itertuples():
        i, j = list(a.obs_names).index(r.cell), list(a.var_names).index(r.gene)
        assert abs(a.layers["logit_diff"][i, j] - r.logit_diff) < 1e-6


if __name__ == "__main__":
    import run_tests

    raise SystemExit(run_tests.main(["", "predictor"]))
