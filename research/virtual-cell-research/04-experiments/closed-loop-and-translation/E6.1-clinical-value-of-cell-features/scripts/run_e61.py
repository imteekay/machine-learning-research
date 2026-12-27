"""E6.1: patient-level evaluation of feature sets (internal validation, Sade-Feldman pre-treatment melanoma)."""
import json, warnings
from pathlib import Path

import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from clinval_mini.evaluate import auroc, boot_auc, boot_delta, calibration, oof, permutation_null
from clinval_mini.features import FEATURE_SETS, Cohort

warnings.filterwarnings("ignore")
root = Path(__file__).resolve().parents[1]; out = root / "results"; out.mkdir(exist_ok=True)
z = np.load(root / "data/cells.npz", allow_pickle=True); meta = pd.read_parquet(root / "data/meta.parquet"); emb = np.load(root / "data/emb.npy")
c = Cohort(z["X"], z["genes"], emb, meta.patient.values, meta.therapy.values, meta.response.values); y = c.y
print(len(c.pts), "patients;", int(y.sum()), "responders;", pd.Series(c.therapy).value_counts().to_dict(), flush=True)
N_PERM = 100
res = {"n_patients": len(y), "n_responders": int(y.sum()), "sets": {}}; P = {}
for name in FEATURE_SETS:
    P[name] = oof(c, name, y, repeats=20)
    lo, hi = boot_auc(P[name], y); null = permutation_null(c, name, y, n=N_PERM)
    res["sets"][name] = {"auroc": auroc(P[name], y), "ci": [lo, hi], "per_repeat_mean": float(np.mean([roc_auc_score(y, p) for p in P[name]])),
                         "perm_null_mean": float(np.mean(null)), "perm_null_p95": float(np.percentile(null, 95)), "perm_p": float((np.sum(np.array(null) >= auroc(P[name], y)) + 1) / (N_PERM + 1)), **calibration(P[name], y)}
    print(f"{name:22s} AUROC {res['sets'][name]['auroc']:.3f} [{lo:.2f}, {hi:.2f}]  null mean {np.mean(null):.2f} p95 {np.percentile(null, 95):.2f}  perm p {res['sets'][name]['perm_p']:.3f}  calib slope {res['sets'][name]['slope']:.2f}", flush=True)
res["delta"] = {}
for name in FEATURE_SETS:
    for base in ("clinical", "ifng"):
        if name != base:
            m, ci = boot_delta(P[name], P[base], y); res["delta"][f"{name} - {base}"] = {"mean": m, "ci": ci}
            print(f"  {name} - {base}: {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
# pseudoreplication: cells as samples (cell-level random split) vs patient-level split, same features and model
pc = PCA(20, random_state=0).fit_transform(c.X[:, c.hvg]); yc = np.array([c.y[c.pts.index(p)] for p in meta.patient.values])
def cellauc(splitter, **kw):
    s = []
    for tr, te in splitter.split(pc, yc, **kw):
        m = LogisticRegression(C=1.0, max_iter=2000).fit(pc[tr], yc[tr]); s.append(roc_auc_score(yc[te], m.predict_proba(pc[te])[:, 1]))
    return float(np.mean(s))
res["leakage"] = {"cell_level_random_split_auroc": cellauc(KFold(5, shuffle=True, random_state=0)), "patient_level_group_split_auroc": cellauc(GroupKFold(5), groups=meta.patient.values)}
print("leakage", res["leakage"])
json.dump(res, open(out / "e61.json", "w"), indent=1)
