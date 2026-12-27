"""Prompt text, split into a shared PREFIX (everything up to the closing line) and a per-gene CUE (the
closing line, which names the target gene). The response is " up" / " down" followed by <eos>.

This file is a verbatim copy of the training code's prompts.py. Do not edit it: the wording, down to
every space, is what the model was fine-tuned on, and tests/test_prompts.py checks it character by
character against the expected strings. A paraphrase here would silently cost accuracy.

A neighbourhood is a dict:
  ct_name  central cell type name (type_name() applied)
  source   e.g. "liver tissue"
  avg      list[str] cell-type-average sentence (already truncated to L genes)
  nbrs     list of (dist, contact, same_type, type_name, genes) sorted nearest first; genes = own sentence
           (ignored when same_type: the average sentence is written instead)
"""
CONTACT = {True: "in direct contact", False: "not in direct contact"}

# Index 0 is the wording used for training and inference. The other entries are paraphrases that were kept
# available for training-time augmentation and are never used at inference.
TASKS = [
    "Your task is to predict whether the target gene is upregulated, downregulated, or unchanged in the central cell compared with the average expression of {ct} cells based on the gene expression of these cells.",
    "Based on this information, determine whether the target gene is upregulated, downregulated, or unchanged in the central cell relative to the average expression of {ct} cells.",
    "Using this information, predict if the target gene in the central cell is upregulated, downregulated, or unchanged compared with the average expression of {ct} cells.",
]
CUES = [
    "So the expression of the target gene in the central cell is up regulated or down regulated given the target gene of {gene} (answer up or down):",
    "So, given the target gene {gene}, is the expression of the target gene in the central cell up regulated or down regulated (answer up or down):",
    "Given the target gene of {gene}, the expression of the target gene in the central cell is (answer up or down):",
]
PAIR_CUE = ("So the expression of the target gene in Cell A is up regulated or down regulated compared with Cell B "
            "given the target gene of {gene} (answer up or down):")


def _parts(nb, tag="", same_text="same cell type as the central cell."):
    attrs = "\n".join(
        f"Cell {tag}{i + 1}: {d:.0f}, {CONTACT[bool(c)]}, " + (same_text if s else f"{tn} cell type.")
        for i, (d, c, s, tn, _) in enumerate(nb["nbrs"]))
    sents = "\n".join(f"Cell {tag}{i + 1}: {' '.join(nb['avg'] if s else g)}."
                      for i, (_, _, s, _, g) in enumerate(nb["nbrs"]))
    return len(nb["nbrs"]), attrs, sents


def direct_prefix(nb, task_idx=0):
    k, attrs, sents = _parts(nb)
    ct = nb["ct_name"]
    return (f"The following are {k + 1} cell sentences from {nb['source']}: a central {ct} cell and its {k} nearest "
            f"neighboring cells. The central cell and the neighboring cells of the same cell type are represented by "
            f"the average expression of {ct} cells. The neighboring cells are located at the following distances "
            f"from the central cell:\n{attrs}\n" + TASKS[task_idx].format(ct=ct)
            + f"\nCell sentences of neighboring cells:\n{sents}\n"
            + f"Central cell cell-type-average expression-derived sentence: {' '.join(nb['avg'])}.\n")


def direct_cue(gene, cue_idx=0):
    return CUES[cue_idx].format(gene=gene)


def pair_prefix(nb_a, nb_b):
    c = nb_a["ct_name"]
    same = "same cell type as the central cells."
    kA, attA, senA = _parts(nb_a, tag="A", same_text=same)
    kB, attB, senB = _parts(nb_b, tag="B", same_text=same)
    return (f"This is a comparison task between two central {c} cells, Cell A and Cell B, from {nb_a['source']}, "
            f"based on their nearest neighboring cells. The following are {kA + kB + 1} cell sentences: the {kA} "
            f"neighboring cells of Cell A, the {kB} neighboring cells of Cell B, and the cell-type-average sentence "
            f"shared by both central cells. Both central cells and the neighboring cells of the same cell type are "
            f"represented by the average expression of {c} cells. "
            f"The neighboring cells of Cell A are located at the following distances from Cell A:\n{attA}\n"
            f"The neighboring cells of Cell B are located at the following distances from Cell B:\n{attB}\n"
            f"Your task is to predict whether the target gene is upregulated or downregulated in Cell A compared "
            f"with Cell B based on the gene expression of these cells.\n"
            f"Cell sentences of neighboring cells of Cell A:\n{senA}\n"
            f"Cell sentences of neighboring cells of Cell B:\n{senB}\n"
            f"Central cell cell-type-average expression-derived sentence (shared by Cell A and Cell B): "
            f"{' '.join(nb_a['avg'])}.\n")


def pair_cue(gene):
    return PAIR_CUE.format(gene=gene)


def neighbourhood(sc, i, k, L):
    """Neighbourhood dict of cell i of a section (k nearest neighbours, L genes per sentence).

    `sc` is anything exposing the section interface: ct, nbr_idx, nbr_dist, nbr_contact, type_names,
    source, cell_sentence(i, L) and avg_sentence(t, L). cs2.section.Section implements it, and so does
    the training cache's SlideCache, which is why this function is shared unchanged between the two.
    """
    t = int(sc.ct[i])
    nbrs = []
    for j, d, c in zip(sc.nbr_idx[i, :k], sc.nbr_dist[i, :k], sc.nbr_contact[i, :k]):
        tj = int(sc.ct[j])
        same = tj == t
        nbrs.append((float(d), bool(c), same, sc.type_names[tj], None if same else sc.cell_sentence(j, L)))
    return dict(ct_name=sc.type_names[t], source=sc.source, avg=sc.avg_sentence(t, L), nbrs=nbrs)

# The fixed head of the closing line belongs to the shared prefix; only " {gene} (answer up or down):" is
# per gene. head + tail == CUES[0] / PAIR_CUE exactly; the assert below is that guarantee.
DIRECT_CUE_HEAD = ("So the expression of the target gene in the central cell is up regulated or down regulated "
                   "given the target gene of")
PAIR_CUE_HEAD = ("So the expression of the target gene in Cell A is up regulated or down regulated compared with "
                 "Cell B given the target gene of")
CUE_TAIL = " {gene} (answer up or down):"
assert DIRECT_CUE_HEAD + CUE_TAIL == CUES[0] and PAIR_CUE_HEAD + CUE_TAIL == PAIR_CUE


def cue_tail(gene):
    return CUE_TAIL.format(gene=gene)
