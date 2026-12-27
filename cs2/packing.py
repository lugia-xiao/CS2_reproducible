"""Prefix-shared packing: one prompt, many genes, one forward pass.

Asking about 500 genes of one cell is 500 questions that share one 2,300-token prompt. Encoding that
prompt 500 times would be almost all of the work, and a conventional KV cache does not help much either,
because the prompt differs from cell to cell so there is nothing to reuse *across* cells.

Instead the prompt and all of its closing lines go into **one** sequence:

    [prefix][cue_1][cue_2]...[prefix_2][cue_2,1]...[pad]

with three parallel arrays — `doc` (which group a token belongs to), `seg` (0 for a prompt token, j for
the j-th closing line) and `position_ids` (each closing line continues its prompt's positions) — and an
attention mask that lets a token attend only to its own group, only to its own group's prompt or itself,
and only backwards. Each question is then computed exactly as if it were alone, while the prompt is
encoded once. It costs about 12-16 tokens per answer instead of ~2,300.

Two details that matter:

* **No gold answer token.** Training packs `cue + [answer]` because the loss needs the answer position.
  Inference reads the hidden state at the *last token of the cue*, and a causal model cannot let a later
  token change it, so dropping the answer is exact, not an approximation. It saves one token in twelve.
* **Padding is nearly free.** The packed length is rounded up to a geometric bucket (x1.0625) so that
  the attention kernel compiles once per bucket instead of once per length - a few per cent of padding
  bought back many times over - and each pad token is given its own negative `doc` id, so pads attend
  only to themselves and cost no real attention.
"""
from __future__ import annotations

import numpy as np

KEY_MULT = 8192        # ex_key = group * KEY_MULT + position within the group


def bucket_len(T, multiple="geo16"):
    """Padded length: 'geo16' rounds up in x1.0625 steps from 8192, which keeps the number of distinct
    lengths bounded (49 up to 256k tokens) at a few per cent of padding on average and 12% at worst;
    'geo' uses x1.125; an integer rounds up to a multiple of it; 0 or None means no padding."""
    if multiple in ("geo", "geo16"):
        r = 1.125 if multiple == "geo" else 1.0625
        b = 8192
        while b < T:
            b = int(np.ceil(b * r / 1024)) * 1024
        return b
    if not multiple:
        return T
    return ((T + int(multiple) - 1) // int(multiple)) * int(multiple)


def pack(groups, pad_id, multiple="geo16"):
    """groups: list of (prefix_ids, [cue_ids, ...]) -> one packed micro-batch.

    Returns input_ids, position_ids, doc, seg, score_pos (the position to read per answer), and the
    token / answer counts. `score_pos` is in plan order: groups ascending, genes ascending within a group.
    """
    ids, pos, doc, seg, score_pos = [], [], [], [], []
    for gi, (pre, cues) in enumerate(groups):
        P = len(pre)
        ids += list(pre)
        pos += list(range(P))
        doc += [gi] * P
        seg += [0] * P
        for si, cue in enumerate(cues, start=1):
            start = len(ids)
            ids += list(cue)
            pos += list(range(P, P + len(cue)))
            doc += [gi] * len(cue)
            seg += [si] * len(cue)
            score_pos.append(start + len(cue) - 1)
    T = len(ids)
    padn = bucket_len(T, multiple) - T
    ids += [pad_id] * padn
    pos += list(range(padn))
    doc += list(range(-1, -padn - 1, -1))        # every pad token is its own document
    seg += [0] * padn
    return dict(input_ids=np.asarray(ids, np.int64), position_ids=np.asarray(pos, np.int64),
                doc=np.asarray(doc, np.int32), seg=np.asarray(seg, np.int32),
                score_pos=np.asarray(score_pos, np.int64),
                n_tokens=int(T), n_padded=int(T + padn), n_examples=int(len(score_pos)))


def estimate_tokens(n_prompt_tokens, n_genes, tokens_per_gene=12):
    """Rough token count of one group, for deciding how many fit under a cap."""
    return int(n_prompt_tokens + n_genes * tokens_per_gene)


def group_into_microbatches(sizes, token_cap):
    """Pack group indices into micro-batches of at most `token_cap` estimated tokens.

    First-fit decreasing over a short window of open micro-batches, so it stays linear for many groups.
    A group larger than the cap gets a micro-batch of its own: a cell's questions are never split across
    forward passes, which keeps one cell's answers in one place for the caller.
    """
    sizes = np.asarray(sizes, dtype=np.float64)
    order = np.argsort(-sizes, kind="stable")
    mbs, loads, window = [], [], 8
    for j in order:
        for m in range(max(0, len(mbs) - window), len(mbs)):
            if loads[m] + sizes[j] <= token_cap:
                mbs[m].append(int(j))
                loads[m] += sizes[j]
                break
        else:
            mbs.append([int(j)])
            loads.append(sizes[j])
    return [sorted(mb) for mb in mbs]
