"""The packing and its masks.

The load-bearing claim of this package is that putting one prompt and many closing lines into a single
sequence gives *exactly* the answers you would get by running each question on its own. Everything else
is bookkeeping. `test_packed_equals_separate_forwards` is the test that checks the claim, on a small
randomly initialized Gemma-2 with both attention layer types, so it runs on a CPU in seconds.
"""
import numpy as np
import torch

from cs2.model import make_masks
from cs2.packing import bucket_len, group_into_microbatches, pack


def _groups():
    return [([101, 102, 103, 104], [[201, 202], [203, 204, 205]]),
            ([111, 112], [[211]])]


def test_pack_layout():
    mb = pack(_groups(), pad_id=0, multiple=0)
    assert list(mb["input_ids"]) == [101, 102, 103, 104, 201, 202, 203, 204, 205, 111, 112, 211]
    #                                <--- prefix 1 --->  <-cue-> <--- cue 2 ---> <pre2-> <cue>
    assert list(mb["doc"]) == [0] * 9 + [1] * 3
    assert list(mb["seg"]) == [0, 0, 0, 0, 1, 1, 2, 2, 2, 0, 0, 1]
    # each closing line continues its own prompt's positions, so a question is positioned as if alone
    assert list(mb["position_ids"]) == [0, 1, 2, 3, 4, 5, 4, 5, 6, 0, 1, 2]
    # the answer is read at the last token of each closing line
    assert list(mb["score_pos"]) == [5, 8, 11]
    assert mb["n_examples"] == 3 and mb["n_tokens"] == 12


def test_pad_tokens_are_their_own_documents():
    mb = pack(_groups(), pad_id=7, multiple=16)
    assert mb["n_padded"] == 16 and mb["n_tokens"] == 12
    assert list(mb["input_ids"][12:]) == [7, 7, 7, 7]
    assert (mb["doc"][12:] < 0).all(), "a pad must not share a document with anything real"
    assert len(set(mb["doc"][12:])) == 4, "and not with another pad either"


def test_bucket_len():
    assert bucket_len(100, 0) == 100
    assert bucket_len(100, 128) == 128
    assert bucket_len(5000, "geo16") == 8192          # the floor
    assert bucket_len(8193, "geo16") == 9216          # 8192 * 1.0625, rounded up to a multiple of 1024
    ratios = []
    for T in range(8193, 262144, 37):
        b = bucket_len(T, "geo16")
        assert b >= T and b % 1024 == 0
        ratios.append(b / T)
    # consecutive buckets differ by a factor of about 1.0625, so the worst case is a little over that and
    # the average is a few per cent - which is what makes the padding cheap enough to be worth the
    # static shapes it buys.
    assert max(ratios) < 1.13, f"worst-case padding {max(ratios):.3f} is larger than one bucket step"
    assert sum(ratios) / len(ratios) < 1.05, "average padding should be a few per cent"
    lengths = {bucket_len(T, "geo16") for T in range(8192, 262144, 97)}
    assert len(lengths) < 80, "a bounded number of distinct lengths, so each compiles once"


def test_microbatches_respect_the_cap():
    rng = np.random.default_rng(0)
    sizes = rng.integers(1000, 40000, 200)
    mbs = group_into_microbatches(sizes, 100_000)
    assert sorted(j for mb in mbs for j in mb) == list(range(200)), "every group placed exactly once"
    for mb in mbs:
        assert len(mb) == 1 or sizes[mb].sum() <= 100_000


def test_a_group_bigger_than_the_cap_gets_its_own_microbatch():
    mbs = group_into_microbatches([500_000, 10, 20], 100_000)
    big = [mb for mb in mbs if 0 in mb][0]
    assert big == [0], "one cell's questions are never split across forward passes"


# ------------------------------------------------------------------ masks
def _reference_allowed(doc, seg, pos, window=None):
    """The mask, written out directly from its definition, for comparison."""
    T = len(doc)
    A = np.zeros((T, T), dtype=bool)
    for q in range(T):
        for kv in range(T):
            ok = (doc[q] == doc[kv]) and kv <= q and (seg[kv] == 0 or seg[kv] == seg[q])
            if ok and window is not None:
                ok = (pos[q] - pos[kv]) < window
            A[q, kv] = ok
    return A


def _arrays(multiple=0):
    mb = pack(_groups(), pad_id=0, multiple=multiple)
    return (torch.as_tensor(mb["doc"], dtype=torch.int32), torch.as_tensor(mb["seg"], dtype=torch.int32),
            torch.as_tensor(mb["position_ids"], dtype=torch.long), mb)


def test_eager_mask_matches_the_definition():
    doc, seg, pos, mb = _arrays()
    m = make_masks(doc, seg, pos, window=4, backend="eager", dtype=torch.float32)
    for key, win in (("full_attention", None), ("sliding_attention", 4)):
        allow = m[key][0, 0].numpy() == 0.0
        ref = _reference_allowed(mb["doc"], mb["seg"], mb["position_ids"], win)
        assert (allow == ref).all(), f"{key} mask differs from its definition"


def test_every_question_sees_its_prompt_and_nothing_elses():
    doc, seg, pos, mb = _arrays()
    allow = make_masks(doc, seg, pos, window=None, backend="eager")["full_attention"][0, 0].numpy() == 0.0
    for e, q in enumerate(mb["score_pos"]):
        kv = np.flatnonzero(allow[q])
        assert (mb["doc"][kv] == mb["doc"][q]).all(), "a question must not see another group"
        seen_segs = set(mb["seg"][kv])
        assert seen_segs <= {0, mb["seg"][q]}, "nor another closing line of its own group"
        assert (mb["seg"][kv] == 0).sum() > 0, "but it must see the shared prompt"


def test_fast_block_masks_are_sound():
    """Blocks marked 'full' really are all-allowed, and no allowed pair lands in a skipped block.

    This is what makes the O((T/B)^2) builder safe to use in place of evaluating the mask on every token
    pair: partial blocks are re-checked inside the kernel, so the only ways to be wrong are to promise a
    block is full when it is not, or to drop one that contains a real pair.
    """
    import os
    from cs2.model import fast_block_masks
    os.environ["C2S_BLOCK_SIZE"] = "8,8"
    try:
        rng = np.random.default_rng(0)
        groups = [([int(x) for x in rng.integers(5, 99, n_pre)],
                   [[int(x) for x in rng.integers(5, 99, 2)] for _ in range(n_cue)])
                  for n_pre, n_cue in [(11, 3), (7, 1), (19, 4)]]
        mb = pack(groups, pad_id=0, multiple=8)
        doc = torch.as_tensor(mb["doc"], dtype=torch.int32)
        seg = torch.as_tensor(mb["seg"], dtype=torch.int32)
        pos = torch.as_tensor(mb["position_ids"], dtype=torch.long)
        T = len(doc)
        for window in (None, 6):
            from cs2.model import _mask_mods
            base, slide = _mask_mods(doc, seg, pos, window or 10 ** 9)
            bm = fast_block_masks(doc, seg, pos, window, base, slide)
            key = "full_attention" if window is None else "sliding_attention"
            ref = _reference_allowed(mb["doc"], mb["seg"], mb["position_ids"], window)
            m = bm[key]
            kv_num, kv_idx = m.kv_num_blocks[0, 0], m.kv_indices[0, 0]
            f_num, f_idx = m.full_kv_num_blocks[0, 0], m.full_kv_indices[0, 0]
            nq, B = T // 8, 8
            for qb in range(nq):
                qs = slice(qb * B, (qb + 1) * B)
                partial = set(int(x) for x in kv_idx[qb, :kv_num[qb]])
                full = set(int(x) for x in f_idx[qb, :f_num[qb]])
                assert not (partial & full), "a block is either partial or full, not both"
                for kb in full:
                    sub = ref[qs, kb * B:(kb + 1) * B]
                    assert sub.all(), f"block ({qb},{kb}) marked full but has disallowed pairs"
                for kb in range(nq):
                    if kb not in partial and kb not in full:
                        sub = ref[qs, kb * B:(kb + 1) * B]
                        assert not sub.any(), f"block ({qb},{kb}) skipped but has allowed pairs"
    finally:
        os.environ.pop("C2S_BLOCK_SIZE", None)


# ------------------------------------------------------------------ the equivalence claim
def _tiny_gemma2(vocab=64):
    from transformers import Gemma2Config, Gemma2ForCausalLM
    cfg = Gemma2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=6,
                       attn_logit_softcapping=50.0, final_logit_softcapping=30.0, max_position_embeddings=64)
    torch.manual_seed(0)
    lm = Gemma2ForCausalLM(cfg)
    lm.config._attn_implementation = "eager"
    lm.eval()
    return lm


def test_packed_equals_separate_forwards():
    """One packed sequence vs one forward pass per question: the same hidden states.

    Both attention layer types are exercised (sliding_window=6 against prompts longer than that), and the
    prompts have different lengths so the position bookkeeping has to be right.
    """
    lm = _tiny_gemma2()
    rng = np.random.default_rng(3)
    groups = [([int(x) for x in rng.integers(5, 60, n_pre)],
               [[int(x) for x in rng.integers(5, 60, n_cue)] for n_cue in cues])
              for n_pre, cues in [(11, [2, 3, 2]), (7, [1]), (15, [4, 2])]]
    mb = pack(groups, pad_id=0, multiple=0)

    with torch.no_grad():
        masks = make_masks(torch.as_tensor(mb["doc"], dtype=torch.int32),
                           torch.as_tensor(mb["seg"], dtype=torch.int32),
                           torch.as_tensor(mb["position_ids"], dtype=torch.long),
                           window=lm.config.sliding_window, backend="eager")
        packed = lm.model(input_ids=torch.as_tensor(mb["input_ids"])[None],
                          position_ids=torch.as_tensor(mb["position_ids"])[None],
                          attention_mask=masks, use_cache=False).last_hidden_state[0]
        got = packed[torch.as_tensor(mb["score_pos"])]

        want = []
        for pre, cues in groups:
            for cue in cues:
                ids = torch.as_tensor(pre + cue)[None]
                out = lm.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                want.append(out[-1])
        want = torch.stack(want)

    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert got.shape == want.shape
    assert err / scale < 1e-5, f"packed and separate forwards disagree: max abs error {err:.3g}"


def test_dropping_the_answer_token_changes_nothing():
    """Training packs the gold answer after each closing line; inference does not.

    A causal model cannot let a later token change an earlier hidden state, so reading the score at the
    last cue token gives the same number either way. This is why the inference layout is exact and not an
    approximation - and the ~8% of tokens saved is real.
    """
    lm = _tiny_gemma2()
    rng = np.random.default_rng(5)
    pre = [int(x) for x in rng.integers(5, 60, 9)]
    cue = [int(x) for x in rng.integers(5, 60, 3)]
    with torch.no_grad():
        short = lm.model(input_ids=torch.as_tensor(pre + cue)[None],
                         use_cache=False).last_hidden_state[0, -1]
        long = lm.model(input_ids=torch.as_tensor(pre + cue + [42])[None],
                        use_cache=False).last_hidden_state[0, -2]
    assert torch.allclose(short, long, atol=1e-6)


if __name__ == "__main__":
    import run_tests

    raise SystemExit(run_tests.main(["", "packing"]))
