import numpy as np, pandas as pd
from curation_mini.sampling import coarse_label, sample_capped, split_donors
from curation_mini.models import Annotator


def test_labels():
    assert coarse_label("naive thymus-derived CD4-positive, alpha-beta T cell") == "CD4"
    assert coarse_label("CD14-positive monocyte") == "Mono"
    assert coarse_label("plasmacytoid dendritic cell") == "DC"
    assert coarse_label("hematopoietic precursor cell") is None


def test_caps_and_donor_split():
    rng = np.random.default_rng(0)
    o = pd.DataFrame({"donor": rng.choice([f"d{i}" for i in range(40)], 5000),
                      "dataset_id": rng.choice(["a", "b", "c", "d"], 5000)})
    s = sample_capped(o, 400, 20, 0.25, 0)
    assert s.groupby("donor").size().max() <= 20 and s.groupby("dataset_id").size().max() <= 100
    tr, te = split_donors(o.donor.values, 0.25, 0)
    assert not (tr & te) and len(te) == 10


def test_annotator_learns_synthetic():
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 900)
    lam = np.full((3, 300), 0.5); lam[0, :30] = 3; lam[1, 30:60] = 3; lam[2, 60:90] = 3
    X = sp.csr_matrix(rng.poisson(lam[y]).astype(np.int32))
    m = Annotator("lr").fit(X[:600], y[:600])
    assert (m.predict(X[600:]) == y[600:]).mean() > 0.9
