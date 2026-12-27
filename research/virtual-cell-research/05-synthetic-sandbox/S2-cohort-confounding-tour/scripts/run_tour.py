"""SYNTHETIC cohort tour. For each dataset profile: PCA colored by label/study/depth/age, how much of the top PCs
each covariate explains, and a shortcut ceiling (can study+age+depth alone predict the label?).
Run: uv run python -I scripts/run_tour.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import data_gallery.generators as g
from data_gallery.profiles import ALL

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 8})


def to_features(name, X):
    """Continuous, comparable representation per view (the normalization a real pipeline would choose)."""
    if name in ("frag_hist", "end_motif"):
        return np.log((X + 0.5) / (X.sum(1, keepdims=True) + 0.5 * X.shape[1]))
    if name in ("meth_counts", "cfrna"):
        return g.log_cpm(X)
    if name == "bin_cov":
        return np.log2((X + 0.5) / (X + 0.5).mean(1, keepdims=True))
    if name == "meth_beta":
        b = np.clip(X, 0.01, 0.99); return np.log(b / (1 - b))
    return X  # protein NPX


def r2(pcs, covariate):
    Z = pd.get_dummies(covariate).values.astype(float) if not pd.api.types.is_numeric_dtype(covariate) else covariate.values[:, None].astype(float)
    return float(np.mean([LinearRegression().fit(Z, pcs[:, i]).score(Z, pcs[:, i]) for i in range(pcs.shape[1])]))


rows = []
for name, f in ALL.items():
    P = f()
    blocks = [StandardScaler().fit_transform(to_features(v, X)) / np.sqrt(X.shape[1]) for v, X in P.views.items()]
    F = np.hstack(blocks)
    pcs = PCA(5, random_state=0).fit_transform(F)
    m = P.meta
    m = m.assign(log_depth=np.log(m.depth), label_s=np.where(m.label == 1, "cancer", "control") if m.label.nunique() > 1 else m.condition)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    cov = [("label_s", "label"), ("study", "study / center"), ("log_depth", "log depth"), ("age", "age")]
    for a, (c, t) in zip(ax, cov):
        if not pd.api.types.is_numeric_dtype(m[c]):
            for i, u in enumerate(sorted(m[c].unique())):
                s = m[c] == u
                a.scatter(pcs[s, 0], pcs[s, 1], s=5, alpha=.6, label=u if len(m[c].unique()) <= 6 else None)
            if len(m[c].unique()) <= 6: a.legend(frameon=False, fontsize=6)
        else:
            sc = a.scatter(pcs[:, 0], pcs[:, 1], s=5, c=m[c], cmap="viridis"); fig.colorbar(sc, ax=a)
        a.set(title=f"colored by {t}", xlabel="PC1", ylabel="PC2")
    fig.suptitle(f"SYNTHETIC: {name} (n={len(m)}, views: {', '.join(P.views)})", x=.01, ha="left", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(OUT / f"SYNTHETIC_pca_{name}.png", dpi=120); plt.close(fig)

    out = {"profile": name, "n": len(m), "cancer_frac": round(m.label.mean(), 2), "n_studies": m.study.nunique(),
           "R2 PCs~label": round(r2(pcs, m.label.astype(float)), 3), "R2 PCs~study": round(r2(pcs, m.study), 3),
           "R2 PCs~depth": round(r2(pcs, m.log_depth), 3)}
    if m.label.nunique() > 1:
        S = pd.get_dummies(m[["study"]]).assign(age=m.age, log_depth=m.log_depth).values.astype(float)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        shortcut = cross_val_predict(HistGradientBoostingClassifier(), S, m.label, cv=cv, method="predict_proba")[:, 1]
        full = cross_val_predict(LogisticRegression(C=.1, max_iter=300), F, m.label, cv=cv, method="predict_proba")[:, 1]
        out |= {"AUC study+age+depth only": round(roc_auc_score(m.label, shortcut), 3),
                "AUC features, random CV": round(roc_auc_score(m.label, full), 3)}
    rows.append(out)

df = pd.DataFrame(rows)
(OUT / "SYNTHETIC_tour_summary.md").write_text("> SYNTHETIC / MOCK. Structure follows the proposal's dataset table; values are assumed.\n\n" + df.to_markdown(index=False) + "\n")
print(df.to_string(index=False))
