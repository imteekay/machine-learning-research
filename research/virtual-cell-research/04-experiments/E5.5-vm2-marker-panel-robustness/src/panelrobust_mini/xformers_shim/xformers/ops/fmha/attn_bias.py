import torch


class BlockDiagonalMask:
    def __init__(self, q_seqlen, kv_seqlen=None):
        self.q_seqlen = list(q_seqlen)
        self.kv_seqlen = list(kv_seqlen) if kv_seqlen is not None else list(q_seqlen)
        self._batch_sizes = None

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)

    def split(self, x):
        parts = torch.split(x, self.q_seqlen, dim=1)
        if self._batch_sizes is None:
            return list(parts)
        out, i = [], 0
        for b in self._batch_sizes:
            out.append(torch.cat(parts[i:i + b], dim=0))
            i += b
        return out
