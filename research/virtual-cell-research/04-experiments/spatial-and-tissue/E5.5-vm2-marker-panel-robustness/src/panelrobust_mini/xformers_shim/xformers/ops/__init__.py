import torch
import torch.nn.functional as F

from . import fmha
from .fmha.attn_bias import BlockDiagonalMask


def unbind(x, dim=0):
    return torch.unbind(x, dim=dim)


def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0):
    """q, k, v: (B, N, H, D). attn_bias: None or BlockDiagonalMask (then B must be 1)."""
    if attn_bias is None:
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=p)
        return out.transpose(1, 2)
    assert isinstance(attn_bias, BlockDiagonalMask) and q.shape[0] == 1
    qs, ks = attn_bias.q_seqlen, attn_bias.kv_seqlen
    if len(set(qs)) == 1 and len(set(ks)) == 1:  # fast path: equal-length blocks -> one batched call
        nb, lq, lk = len(qs), qs[0], ks[0]
        qq = q[0].reshape(nb, lq, *q.shape[2:]).transpose(1, 2)
        kk = k[0].reshape(nb, lk, *k.shape[2:]).transpose(1, 2)
        vv = v[0].reshape(nb, lk, *v.shape[2:]).transpose(1, 2)
        out = F.scaled_dot_product_attention(qq, kk, vv, dropout_p=p)
        return out.transpose(1, 2).reshape(1, nb * lq, *q.shape[2:])
    outs, qo, ko = [], 0, 0
    for lq, lk in zip(qs, ks):
        qq = q[:, qo:qo + lq].transpose(1, 2)
        kk = k[:, ko:ko + lk].transpose(1, 2)
        vv = v[:, ko:ko + lk].transpose(1, 2)
        outs.append(F.scaled_dot_product_attention(qq, kk, vv, dropout_p=p).transpose(1, 2))
        qo, ko = qo + lq, ko + lk
    return torch.cat(outs, dim=1)


def index_select_cat(*args, **kwargs):
    raise NotImplementedError("training-only path, not provided by the shim")


def scaled_index_add(*args, **kwargs):
    raise NotImplementedError("training-only path, not provided by the shim")
