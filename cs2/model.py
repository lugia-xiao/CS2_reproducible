"""The model wrapper: attention masks for the packed layout, and one logit difference per answer.

Two attention backends:

* **flex** (default on CUDA) — PyTorch FlexAttention with a `BlockMask`. This is what training used and
  what makes large packed micro-batches affordable. The block masks are built from per-block summaries
  in O((T/B)^2) instead of evaluating the mask on all T^2 token pairs: a block pair is marked *full* only
  when every token pair in it is provably allowed, skipped only when none can be, and anything else is
  marked partial and evaluated exactly inside the kernel. Against the exhaustive builder this gives
  identical block sets and identical attention outputs, in about 2 ms instead of up to 10 s.
* **eager** (CPU, or `backend="eager"`) — a dense additive mask. Correct and simple, but it materializes
  a T x T float matrix per mask, so it is for small jobs and for testing. Keep the token cap low.

Gemma-2 specifics that the masks have to respect: half the layers attend only within a 4096-token
sliding window, and attention logits are soft-capped at 50 while the final logits are soft-capped at 30.
The window is applied to `position_ids`, not to positions in the packed sequence, so a question sees
exactly the same context as it would on its own. Both caps are kept: they were active during training,
and the answer head reads the capped logits.

Only two rows of the 256k-row LM head are ever multiplied - the ones for " up" and " down" - computed in
fp32 after the soft cap. The score of an answer is `logit(" up") - logit(" down")`.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

NEG = torch.finfo(torch.float32).min / 4        # additive-mask "disallowed"; /4 keeps later sums finite


# ---------------------------------------------------------------- FlexAttention plumbing
def _flex_same_dtype(module, query, key, value, attention_mask, scaling=None, softcap=None, **kwargs):
    """fp32 weights under bf16 autocast leave Gemma-2's rotary embedding returning fp32 q/k while v is
    bf16. SDPA casts silently; FlexAttention refuses. Cast q/k to v's dtype and call flex attention."""
    from torch.nn.attention.flex_attention import flex_attention as _flex
    from transformers.integrations.flex_attention import flex_attention_forward
    dt = value.dtype
    q, k = query.to(dt), key.to(dt)
    ko = kwargs.get("kernel_options")
    if ko and ko.get("BACKEND") == "FLASH":
        # The FlashAttention-4 backend: call flex directly WITHOUT the log-sum-exp output, which the
        # SM100 head_dim-256 backward cannot differentiate through. The output is identical.
        def score_mod(score, b, h, qi, ki):
            return softcap * torch.tanh(score / softcap)

        fn = _COMPILED.setdefault("flash", torch.compile(_flex, dynamic=False))
        out = fn(q, k, value, score_mod=score_mod if softcap else None, block_mask=attention_mask,
                 enable_gqa=True, scale=scaling, kernel_options=ko)
        return out.transpose(1, 2).contiguous(), None
    return flex_attention_forward(module, q, k, value, attention_mask, scaling=scaling, softcap=softcap,
                                  **kwargs)


_COMPILED: dict = {}
_REGISTERED = False


def register_flex_attention():
    global _REGISTERED
    if not _REGISTERED:
        from transformers import AttentionInterface
        AttentionInterface.register("flex_attention", _flex_same_dtype)
        _REGISTERED = True


def block_size():
    """(Q, KV) block size of the BlockMask. FlexAttention's FLASH backend on sm100 needs (256, 128)."""
    return tuple(int(x) for x in os.environ.get("C2S_BLOCK_SIZE", "128,128").split(","))


def kernel_options():
    v = os.environ.get("C2S_FLEX_KERNEL_OPTIONS")
    return json.loads(v) if v else None


# ---------------------------------------------------------------- masks
def _block_stats(doc, seg, pos, S):
    """Per block of S tokens: the document range, whether it holds a prompt token, the closing-line range,
    the position range over real (non-pad) tokens, whether the block is one document made entirely of real
    prompt tokens, and whether it contains padding."""
    real = doc >= 0
    big = torch.iinfo(torch.int32).max
    d, s_, p, r = (x.view(-1, S) for x in (doc, seg, pos.to(torch.int32), real))
    inf, ninf = torch.full_like(d, big), torch.full_like(d, -big)
    st = dict(dmin=torch.where(r, d, inf).amin(1), dmax=torch.where(r, d, ninf).amax(1),
              has0=(r & (s_ == 0)).any(1),
              smin=torch.where(r & (s_ > 0), s_, inf).amin(1), smax=torch.where(r & (s_ > 0), s_, ninf).amax(1),
              pmin=torch.where(r, p, inf).amin(1), pmax=torch.where(r, p, ninf).amax(1),
              pad=(~r).any(1), allpre=(r & (s_ == 0)).all(1))
    st["one_doc"] = r.all(1) & (st["dmin"] == st["dmax"])
    return st


def fast_block_masks(doc, seg, pos, window, mask_mod_full, mask_mod_slide):
    from torch.nn.attention.flex_attention import BlockMask
    T = doc.shape[0]
    QB, KB = block_size()
    q, k = _block_stats(doc, seg, pos, QB), _block_stats(doc, seg, pos, KB)
    nq, nk = T // QB, T // KB
    qs = torch.arange(nq, device=doc.device)[:, None] * QB
    ks = torch.arange(nk, device=doc.device)[None, :] * KB
    causal_any = ks <= qs + QB - 1
    before_all = ks + KB - 1 < qs
    doc_ov = torch.maximum(q["dmin"][:, None], k["dmin"][None]) <= torch.minimum(q["dmax"][:, None], k["dmax"][None])
    seg_ov = torch.maximum(q["smin"][:, None], k["smin"][None]) <= torch.minimum(q["smax"][:, None], k["smax"][None])
    vis = causal_any & doc_ov & (k["has0"][None] | seg_ov)
    pad_diag = (q["pad"][:, None] & k["pad"][None]) & (ks < qs + QB) & (qs < ks + KB)   # pads see themselves
    full = (before_all & q["one_doc"][:, None] & k["one_doc"][None] & k["allpre"][None]
            & (q["dmin"][:, None] == k["dmin"][None]))

    def build(any_, full_, mm):
        part = any_ & ~full_
        kn = part.sum(1, dtype=torch.int32)[None, None]
        ki = torch.argsort((~part).to(torch.int8), dim=1, stable=True).to(torch.int32)[None, None]
        fn = full_.sum(1, dtype=torch.int32)[None, None]
        fi = torch.argsort((~full_).to(torch.int8), dim=1, stable=True).to(torch.int32)[None, None]
        return BlockMask.from_kv_blocks(kn, ki, fn, fi, BLOCK_SIZE=(QB, KB), mask_mod=mm, seq_lengths=(T, T))

    out = {"full_attention": build(vis | pad_diag | full, full, mask_mod_full)}
    if window is None or int(pos.max()) < window:
        out["sliding_attention"] = out["full_attention"]
        return out
    out_win = q["pmin"][:, None] - k["pmax"][None] >= window          # every pair outside the window
    in_win = q["pmax"][:, None] - k["pmin"][None] < window            # every pair inside the window
    out["sliding_attention"] = build((vis & ~out_win) | pad_diag, full & in_win, mask_mod_slide)
    return out


def _mask_mods(doc, seg, pos, window):
    def base(b, h, q, kv):
        return (doc[q] == doc[kv]) & (kv <= q) & ((seg[kv] == 0) | (seg[kv] == seg[q]))

    def sliding(b, h, q, kv):
        return base(b, h, q, kv) & (pos[q] - pos[kv] < window)

    return base, sliding


def make_masks(doc, seg, pos, window, backend="flex", dtype=torch.float32):
    """Attention masks for one packed sequence, as the dict Gemma-2 expects.

    A token may attend to another when they are in the same group, the other is not later, and the other
    is either a prompt token or in the same closing line. Pads are their own groups, so they see only
    themselves and nothing real ever sees them.
    """
    base, sliding = _mask_mods(doc, seg, pos, window)
    if backend == "flex":
        return fast_block_masks(doc, seg, pos, window, base, sliding)
    # eager: dense additive masks, (1, 1, T, T)
    T = doc.shape[0]
    same_doc = doc[:, None] == doc[None, :]
    causal = torch.arange(T, device=doc.device)[None, :] <= torch.arange(T, device=doc.device)[:, None]
    visible_kv = (seg[None, :] == 0) | (seg[None, :] == seg[:, None])
    allow = same_doc & causal & visible_kv
    full = torch.where(allow, torch.zeros((), dtype=dtype, device=doc.device),
                       torch.full((), NEG, dtype=dtype, device=doc.device))[None, None]
    if window is None or int(pos.max()) < window:
        return {"full_attention": full, "sliding_attention": full}
    inside = (pos[:, None] - pos[None, :]) < window
    slide = torch.where(allow & inside, torch.zeros((), dtype=dtype, device=doc.device),
                        torch.full((), NEG, dtype=dtype, device=doc.device))[None, None]
    return {"full_attention": full, "sliding_attention": slide}


# ---------------------------------------------------------------- the scorer
class Scorer:
    """A loaded checkpoint, ready to answer packed micro-batches."""

    def __init__(self, lm, up_id: int, down_id: int, backend="flex", device=None):
        self.lm = lm
        self.up_id, self.down_id = int(up_id), int(down_id)
        self.backend = backend
        self.device = device or next(lm.parameters()).device
        self.window = getattr(lm.config, "sliding_window", None)
        self.cap = getattr(lm.config, "final_logit_softcapping", None)
        self.kernel_options = kernel_options() if backend == "flex" else None
        self.head = lm.lm_head.weight.detach()[[self.up_id, self.down_id]]

    @torch.no_grad()
    def score(self, mb: dict) -> np.ndarray:
        """logit(' up') - logit(' down') for every answer of one packed micro-batch, in plan order."""
        dev = self.device
        ids = torch.as_tensor(mb["input_ids"], dtype=torch.long, device=dev)
        pos = torch.as_tensor(mb["position_ids"], dtype=torch.long, device=dev)
        doc = torch.as_tensor(mb["doc"], dtype=torch.int32, device=dev)
        seg = torch.as_tensor(mb["seg"], dtype=torch.int32, device=dev)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else _null()
        with amp:
            masks = make_masks(doc, seg, pos, self.window, self.backend,
                               dtype=next(self.lm.parameters()).dtype)
            kw = {"kernel_options": self.kernel_options} if self.kernel_options else {}
            out = self.lm.model(input_ids=ids[None], position_ids=pos[None], attention_mask=masks,
                                use_cache=False, **kw)
            h = out.last_hidden_state[0].index_select(0, torch.as_tensor(mb["score_pos"], dtype=torch.long,
                                                                        device=dev))
            z = h.float() @ self.head.float().T
            if self.cap:
                z = torch.tanh(z / self.cap) * self.cap
        return (z[:, 0] - z[:, 1]).float().cpu().numpy()


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def load_model(path, *, device=None, dtype=None, backend=None):
    """Load a checkpoint for inference. Returns (lm, backend, device).

    backend defaults to 'flex' on CUDA and 'eager' elsewhere; dtype to bfloat16 on CUDA and float32 on
    CPU (bf16 on CPU is slow and, for a 2.6 B model, often slower than fp32).
    """
    from transformers import AutoModelForCausalLM
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if backend is None:
        backend = "flex" if device.type == "cuda" else "eager"
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if backend == "flex":
        register_flex_attention()
    attn = "flex_attention" if backend == "flex" else "eager"
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=attn)
    lm.config.use_cache = False
    lm.eval().to(device)
    return lm, backend, device
