"""The prompt wording is the interface to the weights: these checks are character-exact on purpose.

If one of them fails after an edit to cs2/prompts.py, the edit is wrong, not the test. The model was
fine-tuned on exactly these strings; a reworded prompt is a different question asked of the same weights,
and it degrades silently rather than raising.
"""
from cs2 import prompts


NB = dict(
    ct_name="Portal Hep",
    source="liver tissue",
    avg=["ALB", "APOA1", "SERPINA1"],
    nbrs=[(12.0, True, False, "Kupffer", ["CD74", "C1QA"]),
          (19.4, False, True, "Portal Hep", None)],
)

DIRECT = (
    "The following are 3 cell sentences from liver tissue: a central Portal Hep cell and its 2 nearest "
    "neighboring cells. The central cell and the neighboring cells of the same cell type are represented "
    "by the average expression of Portal Hep cells. The neighboring cells are located at the following "
    "distances from the central cell:\n"
    "Cell 1: 12, in direct contact, Kupffer cell type.\n"
    "Cell 2: 19, not in direct contact, same cell type as the central cell.\n"
    "Your task is to predict whether the target gene is upregulated, downregulated, or unchanged in the "
    "central cell compared with the average expression of Portal Hep cells based on the gene expression "
    "of these cells.\n"
    "Cell sentences of neighboring cells:\n"
    "Cell 1: CD74 C1QA.\n"
    "Cell 2: ALB APOA1 SERPINA1.\n"
    "Central cell cell-type-average expression-derived sentence: ALB APOA1 SERPINA1.\n"
)


def test_direct_prefix_is_exact():
    assert prompts.direct_prefix(NB) == DIRECT


def test_cue_head_plus_tail_is_the_whole_closing_line():
    # The split into a shared head and a per-gene tail must be lossless: this is what makes one prompt
    # serve many genes without changing any single question.
    assert prompts.DIRECT_CUE_HEAD + prompts.cue_tail("ALB") == prompts.CUES[0].format(gene="ALB")
    assert prompts.PAIR_CUE_HEAD + prompts.cue_tail("ALB") == prompts.PAIR_CUE.format(gene="ALB")


def test_cue_tail_carries_the_gene_and_the_instruction():
    assert prompts.cue_tail("MKI67") == " MKI67 (answer up or down):"


def test_distances_are_rounded_to_whole_micrometres():
    # 19.4 um is written as "19": the training prompts rounded, and a decimal point would retokenize
    # the number into different tokens than the model ever saw.
    assert "Cell 2: 19, not in direct contact" in prompts.direct_prefix(NB)


def test_same_type_neighbour_gets_the_average_sentence_not_its_own():
    # Neighbour 2 is the central cell's type, so the prompt must repeat the type-average sentence for it;
    # its own expression is deliberately not shown, because it would leak the answer.
    text = prompts.direct_prefix(NB)
    assert "Cell 2: ALB APOA1 SERPINA1." in text
    assert "same cell type as the central cell" in text


def test_pair_prompt_describes_two_neighbourhoods_of_one_type():
    other = dict(NB, nbrs=[(8.0, True, False, "Endothelial", ["PECAM1", "VWF"])])
    text = prompts.pair_prefix(NB, other)
    assert "Cell A" in text and "Cell B" in text
    assert text.count("average expression of Portal Hep cells") >= 1
    assert "PECAM1 VWF" in text


if __name__ == "__main__":
    import run_tests

    raise SystemExit(run_tests.main(["", "prompts"]))
