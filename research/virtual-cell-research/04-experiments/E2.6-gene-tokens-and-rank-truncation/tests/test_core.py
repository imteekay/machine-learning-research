import numpy as np, scipy.sparse as sp
from gene_tokens_mini import top_k_sentences, shuffle_order, sentence_matrix, cpm_log1p, multi_token_share


def test_top_k_order_and_pad():
    X = sp.csr_matrix(np.array([[0, 5, 1, 3], [2, 0, 0, 0]], dtype=float))
    s = top_k_sentences(X, 3)
    assert s[0].tolist() == [1, 3, 2] and s[1].tolist() == [0, -1, -1]


def test_ties_break_by_gene_index():
    s = top_k_sentences(sp.csr_matrix(np.array([[2.0, 2.0, 2.0]])), 2)
    assert s[0].tolist() == [0, 1]


def test_allowed_restricts():
    X = sp.csr_matrix(np.array([[9.0, 5, 1, 3]]))
    assert top_k_sentences(X, 2, allowed=np.array([2, 3]))[0].tolist() == [3, 2]


def test_shuffle_keeps_set():
    s = np.array([[4, 1, 7, 2, -1]], dtype=np.int32); t = shuffle_order(s, 1)
    assert sorted(t[0][:4]) == [1, 2, 4, 7] and t[0][4] == -1


def test_sentence_matrix_weights():
    M = sentence_matrix(np.array([[2, 0]], dtype=np.int32), 3).toarray()
    assert M[0, 2] == 1.0 and M[0, 0] == 0.5
    assert sentence_matrix(np.array([[2, 0]], dtype=np.int32), 3, weighted=False).toarray().sum() == 2


def test_cpm_depth_invariance():
    a = sp.csr_matrix(np.array([[1.0, 3, 0]])); b = a * 10
    assert np.allclose(cpm_log1p(a).toarray(), cpm_log1p(b).toarray())


def test_multi_token_share():
    class T:  # toy tokenizer: one token per 3 characters
        def encode(self, s, add_special_tokens=False): return list(range(-(-len(s) // 3)))
    share, mean, n = multi_token_share(["AB", "ABCD", "ABCDEFGHI"], T())
    assert abs(share - 2 / 3) < 1e-9 and n.tolist() == [1, 2, 3]
