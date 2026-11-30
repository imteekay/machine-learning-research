import numpy as np, pandas as pd
from bystander_mini.core import ring_effects, pearson, skill, label_of, lesion_table


def tissue(effect=1.0, seed=0, n=2500, g=60):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 6000, size=(n, 2))
    les_centres = {"Tgfbr2_1": (1500, 1500), "KP_1": (4500, 4500)}
    les = np.full(n, "", dtype=object)
    d_to = {}
    for L, c in les_centres.items():
        d = np.linalg.norm(xy - np.array(c), axis=1); d_to[L] = d; les[d < 300] = L
    Z = rng.normal(size=(n, g)).astype(np.float32)
    nontum = les == ""
    d = d_to["Tgfbr2_1"]
    # planted: Tgfbr2 lesion changes genes 0..19 of neighbours within ~250 um of the lesion edge
    Z[nontum & (d < 550), :20] += effect * np.exp(-(d[nontum & (d < 550)] - 300) / 120)[:, None]
    ann = pd.DataFrame({"phenotypes": np.where(les == "", "NA", les), "kmeans": "normal"})
    return Z, xy, ann


def test_label_and_lesions():
    assert label_of("Tgfbr2_4-1") == "Tgfbr2" and label_of("KP_2-1") == "KP"
    assert set(lesion_table(pd.DataFrame({"phenotypes": ["NA", "periphery", "KP_1-1"]})).tolist()) == {"", "KP_1-1"}


def test_planted_ring_effect_decays():
    Z, xy, ann = tissue(effect=1.5)
    # shrink far-field requirement for the toy size by checking relative values
    e = ring_effects(Z, xy, ann, {"Tgfbr2_1": "Tgfbr2", "KP_1": "KP"})
    ko, kp = e["Tgfbr2"], e["KP"]
    d1, d3 = (ko[0] - kp[0])[:20].mean(), (ko[2] - kp[2])[:20].mean()
    assert d1 > 0.4 and d1 > d3 + 0.2
    assert abs((ko[0] - kp[0])[20:].mean()) < 0.3  # unaffected genes stay near zero


def test_metrics():
    a = np.arange(20.0)
    assert pearson(a, a * 2) > 0.99 and skill(a, a) == 1.0 and abs(skill(np.zeros(20), a)) < 1e-9
