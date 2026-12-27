"""Preprocessing: does an h5ad become the section the prompt builder expects?"""
import numpy as np
import scipy.sparse as sp

from cs2.section import (Section, cell_sentences, knn_and_contact, normalize_csr, section_seed,
                         source_text, type_name)


def _toy(n_side=10, seed=0):
    import sys
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))
    import make_toy_section
    import tempfile
    import os
    path = os.path.join(tempfile.mkdtemp(), "toy.h5ad")
    make_toy_section.make(path, n_side=n_side, seed=seed)
    return path


def test_source_and_type_names():
    assert source_text("liver") == "liver tissue"
    assert source_text("lung tissue") == "lung tissue"       # not doubled
    assert type_name("Kupffer cell") == "Kupffer"
    assert type_name("T cells") == "T"
    assert type_name("Hepatocyte") == "Hepatocyte"


def test_cell_sentence_is_descending_by_count():
    X = sp.csr_matrix(np.array([[0, 5, 3, 0, 9], [1, 0, 0, 2, 0]], dtype=np.float32))
    s = cell_sentences(X, 5, np.random.default_rng(0))
    assert list(s[0][:3]) == [4, 1, 2]                       # 9 > 5 > 3
    assert list(s[1][:2]) == [3, 0]                          # 2 > 1
    assert s[1][2] == -1                                     # unexpressed genes are not in the sentence


def test_cell_sentence_breaks_ties_at_random_but_reproducibly():
    X = sp.csr_matrix(np.ones((1, 8), dtype=np.float32))     # every gene tied
    a = cell_sentences(X, 8, np.random.default_rng(section_seed("s")))
    b = cell_sentences(X, 8, np.random.default_rng(section_seed("s")))
    c = cell_sentences(X, 8, np.random.default_rng(section_seed("other")))
    assert (a == b).all(), "the same section name must give the same sentence"
    assert sorted(a[0]) == list(range(8))
    assert not (a == c).all(), "a different section name should shuffle ties differently"


def test_ranking_is_the_same_before_and_after_normalization():
    # Why the sentence can be built from raw counts: normalize_total + log1p is monotone within a cell.
    rng = np.random.default_rng(1)
    X = sp.csr_matrix(rng.poisson(2.0, (30, 40)).astype(np.float32))
    raw = cell_sentences(X, 40, np.random.default_rng(7))
    norm = cell_sentences(normalize_csr(X), 40, np.random.default_rng(7))
    assert (raw == norm).all()


def test_normalize_matches_scanpy_definition():
    X = sp.csr_matrix(np.array([[1, 3, 0], [0, 0, 4]], dtype=np.float32))
    E = normalize_csr(X).toarray()
    assert np.allclose(E[0], np.log1p(np.array([2500.0, 7500.0, 0.0])))
    assert np.allclose(E[1], np.log1p(np.array([0.0, 0.0, 10000.0])))


def test_knn_excludes_self_and_is_sorted():
    xy = np.array([[0.0, 0], [1, 0], [3, 0], [10, 0], [11, 0]])
    idx, dist, contact = knn_and_contact(xy, 2)
    assert (idx[:, 0] != np.arange(5)).all(), "a cell is never its own neighbour"
    assert list(idx[0]) == [1, 2]
    assert np.allclose(dist[0], [1.0, 3.0])
    assert (np.diff(dist, axis=1) >= 0).all(), "nearest first"


def test_knn_handles_duplicate_coordinates():
    xy = np.array([[0.0, 0], [0, 0], [0, 0], [5, 5], [6, 6]])     # three cells on one spot
    idx, dist, _ = knn_and_contact(xy, 2)
    assert (idx[:, 0] != np.arange(5)).all()
    assert np.isfinite(dist).all()


def test_contact_is_a_delaunay_edge():
    # On a square grid, each interior cell touches its 4 orthogonal neighbours (and one diagonal, which
    # QJ's joggling picks); the far corner is never in contact.
    g = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(-1, 2).astype(float) * 10
    idx, dist, contact = knn_and_contact(g, 8)
    assert contact[:, 0].all(), "the nearest neighbour on a grid is always a Delaunay edge"
    far = dist > 25
    assert not contact[far].any(), "cells more than two grid steps apart are not Delaunay neighbours"


def test_section_from_h5ad_end_to_end():
    sec = Section.from_h5ad(_toy(), organ="liver")
    assert sec.n == 100
    assert sec.source == "liver tissue"
    assert set(sec.types) <= {"Hepatocyte", "Kupffer cell", "Endothelial cell"}
    assert sec.sent.shape[1] == 100 and sec.nbr_idx.shape[1] == 20
    assert not sec.normalized_input, "Poisson counts should be detected as raw"
    nb = sec.neighborhood(0, k=10, L=50)
    assert len(nb["nbrs"]) == 10
    assert nb["source"] == "liver tissue"
    assert all(isinstance(g, str) for g in nb["avg"])
    # a neighbour of the central cell's type carries no sentence of its own
    for d, c, same, tn, genes in nb["nbrs"]:
        assert (genes is None) == same
        assert d >= 0 and isinstance(c, (bool, np.bool_))


def test_type_average_is_per_section_and_ranked():
    sec = Section.from_h5ad(_toy(), organ="liver")
    hep = sec.types.index("Hepatocyte")
    avg = sec.avg_sentence(hep, 10)
    assert len(avg) == 10
    # the toy hepatocyte programme is the first 16 genes plus housekeeping; ALB should rank high
    assert "ALB" in sec.avg_sentence(hep, 30)


def test_tie_break_seed_follows_the_training_convention():
    """Genes with equal counts have no intrinsic order, so one is drawn - and the draw must be the same
    one training made, or a section the model was trained on is presented to it differently than it was
    trained. The training cache seeded it on "<dataset_id>|<sample_id>", so a file carrying those two obs
    columns is seeded the same way.
    """
    import anndata as ad
    from cs2.section import section_seed
    a = ad.read_h5ad(_toy())
    a.obs["dataset_id"] = "Some_Dataset"
    a.obs["sample_id"] = "Sample_01"
    sec = Section.from_anndata(a, organ="liver")
    assert sec.seed_key == "Some_Dataset|Sample_01"
    # the same rule the training code used: crc32 of the two ids joined by a pipe
    import zlib
    assert section_seed(sec.seed_key) == zlib.crc32(b"Some_Dataset|Sample_01") % (2 ** 32)
    # an explicit key wins, and a file without the columns falls back to the section name
    assert Section.from_anndata(a, organ="liver", seed_key="k").seed_key == "k"
    del a.obs["dataset_id"]
    assert Section.from_anndata(a, name="sec7", organ="liver").seed_key == "sec7"


def test_ties_are_the_only_thing_the_seed_changes():
    """Two seeds give the same ranking by expression: only the order inside a tie group moves."""
    import anndata as ad
    import scipy.sparse as sp
    path = _toy()
    a = ad.read_h5ad(path)
    s1 = Section.from_anndata(a, organ="liver", seed_key="one")
    s2 = Section.from_anndata(a, organ="liver", seed_key="two")
    X = sp.csr_matrix(a.X)
    assert not (s1.sent == s2.sent).all(), "different seeds should order tied genes differently"
    for i in range(0, s1.n, 7):
        x = X[i].toarray().ravel()
        v1 = [x[g] for g in s1.sent[i] if g >= 0]
        v2 = [x[g] for g in s2.sent[i] if g >= 0]
        assert v1 == v2, "the sequence of expression values must not depend on the seed"


def test_missing_cell_type_is_a_clear_error():
    import anndata as ad
    a = ad.read_h5ad(_toy())
    del a.obs["cell_type"]
    try:
        Section.from_anndata(a, organ="liver")
    except KeyError as e:
        assert "cell_type" in str(e) and "obs" in str(e)
    else:
        raise AssertionError("a missing cell-type column must raise")


def test_missing_coordinates_is_a_clear_error():
    import anndata as ad
    a = ad.read_h5ad(_toy())
    del a.obsm["spatial"]
    try:
        Section.from_anndata(a, organ="liver")
    except KeyError as e:
        assert "coordinates" in str(e)
    else:
        raise AssertionError("missing coordinates must raise")


def test_normalized_input_is_detected_and_not_normalized_twice():
    import anndata as ad
    a = ad.read_h5ad(_toy())
    a.X = normalize_csr(sp.csr_matrix(a.X)).toarray()
    sec = Section.from_anndata(a, organ="liver")
    assert sec.normalized_input, "log1p values (max < 20) should be detected as already normalized"


if __name__ == "__main__":
    import run_tests

    raise SystemExit(run_tests.main(["", "section"]))
