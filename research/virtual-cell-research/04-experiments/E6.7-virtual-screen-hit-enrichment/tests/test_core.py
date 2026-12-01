import numpy as np
from hit_enrichment import program_columns, program_score, hit_threshold, screen_precision, hit_rate_curve, enrichment, tanimoto_knn_scores


def test_program_columns_and_score():
    cols = program_columns(["A", "HLA-A", "B2M", "Z"]); assert cols.tolist() == [1, 2]
    assert np.allclose(program_score(np.array([[0, 2.0, 4.0, 9]]), cols), 3.0)


def test_threshold_never_negative():
    assert hit_threshold(np.array([-5.0, -4, -3, -2, -1])) == 0.0 and hit_threshold(np.arange(11.0)) == 9.0


def test_perfect_and_worst_screen():
    hit = np.zeros(40, bool); hit[:20] = True; assert screen_precision(np.r_[np.ones(20), np.zeros(20)], hit)[0] == 1.0
    assert screen_precision(np.r_[np.zeros(20), np.ones(20)], hit)[0] == 0.0
    assert screen_precision(np.ones(5), hit[:5]) is None


def test_random_ranking_enrichment_about_one():
    rng = np.random.default_rng(0); P, B = [], []
    for _ in range(300):
        h = rng.random(100) < 0.1; r = screen_precision(rng.random(100), h, rng=rng); P.append(r[0]); B.append(r[1])
    e, lo, hi = enrichment(P, B); assert lo < 1.0 < hi


def test_curve_monotone_hits_for_perfect_ranker():
    hit = np.arange(30) < 10; c = hit_rate_curve(hit.astype(float), hit, [1, 5, 10, 20]); assert c.tolist() == [1, 1, 1, 0.5]


def test_tanimoto_knn_picks_identical():
    Ftr = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], bool); s = tanimoto_knn_scores(np.array([[1, 1, 0, 0]], bool), Ftr, np.array([10.0, 0.0]), k=1); assert s[0] == 10.0
