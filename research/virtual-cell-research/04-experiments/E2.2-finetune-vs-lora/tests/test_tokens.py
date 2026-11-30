import os, pickle
import numpy as np, pytest, scipy.sparse as sp
from peft_mini.safeio import load_plain
from peft_mini.tokenize import rank_tokens, build_gene_maps


def test_rank_order_uses_median_scaling():
    X = sp.csr_matrix(np.array([[10, 10, 1, 0]], dtype=np.float32))
    cols, tok, med = np.array([0, 1, 2, 3]), np.array([5, 6, 7, 8]), np.array([1.0, 10.0, 0.1, 1.0])
    t = rank_tokens(X, cols, tok, med, length=4)[0]
    assert list(t[:3]) == [7, 5, 6] and t[3] == 0  # 1/0.1 > 10/1 > 10/10; zero gene dropped, padded


def test_gene_map_drops_unknown():
    cols, tok, med = build_gene_maps(["A", "B", "C"], {"A": "e1", "B": "e2"}, {"e1": 2, "e2": 3}, {"e1": 1.0})
    assert list(cols) == [0] and list(tok) == [2]


def test_unpickler_refuses_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("true",))
    f = tmp_path / "x.pkl"; f.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        load_plain(f)
