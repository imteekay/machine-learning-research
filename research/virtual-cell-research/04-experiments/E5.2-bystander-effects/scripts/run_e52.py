import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from bystander_mini.core import load_section, lognorm, lesion_table, label_of, section_effect, pearson, skill, RINGS
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results"; out.mkdir(exist_ok=True)
raw = root / "data/raw/x"
SECT = {"KP_1": "GSM5808054", "KP_2": "GSM5808055", "KP_3": "GSM5808056", "KP_4": "GSM5808057"}
S = {k: load_section(raw, g, k) for k, g in SECT.items()}
genes = S["KP_1"]["genes"]; assert all((v["genes"] == genes).all() for v in S.values())
Zs = {k: lognorm(v["X"]) for k, v in S.items()}
allZ = np.vstack(list(Zs.values())); hvg = np.argsort(-allZ.var(0))[:2000]
tgf = [i for i, g in enumerate(genes) if g in {"Col1a1","Col1a2","Col3a1","Fn1","Serpine1","Ccn2","Acta2","Tgfb1","Tgfbi","Postn","Lum","Dcn","Timp1","Sparc"}]
for k, v in S.items():
    les = lesion_table(v["ann"]).values
    print(k, v["X"].shape[0], "spots; lesions:", {L: int((les == L).sum()) for L in sorted(set(les) - {""})}, flush=True)
labels_in = {k: sorted({label_of(L) for L in set(lesion_table(v["ann"]).values) - {""}}) for k, v in S.items()}

def effects(perm_rng=None, cls="normal"):
    """section -> label -> [ring, genes] effect (KO - KP); with perm_rng the lesion labels are shuffled within each section."""
    E = {}
    for k, v in S.items():
        lesions = sorted(set(lesion_table(v["ann"]).values) - {""})
        lab = {L: label_of(L) for L in lesions}
        if perm_rng is not None:
            vals = list(lab.values()); perm_rng.shuffle(vals); lab = dict(zip(lesions, vals))
        E[k] = {g: section_effect(Zs[k], v["xy"], v["ann"], g, labels=lab, bystander_class=cls) for g in set(lab.values()) - {"KP"}}
    return E

def score(E, label):
    secs = [k for k in E if E[k].get(label) is not None]
    rows = []
    for held in secs:
        others = [k for k in secs if k != held]
        if not others: continue
        pred = np.nanmean(np.stack([E[k][label] for k in others]), 0); obs = E[held][label]
        for r in range(len(RINGS)):
            rows.append({"label": label, "held": held, "ring": r + 1, "pearson": pearson(pred[r][hvg], obs[r][hvg]),
                         "skill": skill(pred[r][hvg], obs[r][hvg]), "obs_tgf_mean": float(np.nanmean(obs[r][tgf])),
                         "pred_tgf_mean": float(np.nanmean(pred[r][tgf]))})
    return pd.DataFrame(rows)

res, summ = {}, {}
for cls in ["normal", "tumor"]:
    E = effects(None, cls)
    for label in ["Tgfbr2", "Ifngr2"]:
        df = score(E, label); df["bystander_class"] = cls; res[(cls, label)] = df
        print(cls, label, "\n", df.round(3).to_string(), flush=True)
allres = pd.concat(res.values()); allres.to_csv(out / "loso_scores.csv", index=False)
# permutation null for the primary statistic: ring-1 Pearson, mean over held-out sections, bystander class normal
n_perm = 100 if a.quick else 1000
E = effects(None, "normal")
obs_stat = {l: float(score(E, l).query("ring==1").pearson.mean()) for l in ["Tgfbr2", "Ifngr2"]}
obs_skill = {l: float(score(E, l).query("ring==1").skill.mean()) for l in ["Tgfbr2", "Ifngr2"]}
def tgf_stat(E, label, rings=(0, 1)):
    v = [np.nanmean(E[k][label][list(rings)][:, tgf]) for k in E if E[k].get(label) is not None]
    return float(np.nanmean(v)) if v else np.nan
tgf_obs = {l: tgf_stat(E, l) for l in ["Tgfbr2", "Ifngr2"]}
tgf_prof = {l: [float(np.nanmean([np.nanmean(E[k][l][r][tgf]) for k in E if E[k].get(l) is not None])) for r in range(4)] for l in ["Tgfbr2", "Ifngr2"]}
tgf_sec = {l: {k: [round(float(np.nanmean(E[k][l][r][tgf])), 3) for r in range(4)] for k in E if E[k].get(l) is not None} for l in ["Tgfbr2", "Ifngr2"]}
tgf_null = {l: [] for l in tgf_obs}
null = {l: [] for l in obs_stat}; nulld = {l: [] for l in obs_stat}
rng = np.random.default_rng(0)
for i in range(n_perm):
    Ep = effects(rng, "normal")
    for l in tgf_obs: tgf_null[l].append(tgf_stat(Ep, l))
    for l in obs_stat:
        sc = score(Ep, l)
        if len(sc): null[l].append(sc.query("ring==1").pearson.mean()); nulld[l].append(sc.query("ring==1").pearson.mean() - sc.query("ring==3").pearson.mean())
for l in obs_stat:
    nl = np.array([x for x in null[l] if np.isfinite(x)])
    df = res[("normal", l)]
    p1, p3 = df.query("ring==1").pearson.mean(), df.query("ring==3").pearson.mean()
    nd = np.array([x for x in nulld[l] if np.isfinite(x)])
    summ[l] = {"ring1_pearson": obs_stat[l], "ring1_skill": (obs_skill[l] if np.isfinite(obs_stat[l]) else None), "ring3_pearson": float(p3),
               "perm_p_ring1": (float((1 + (nl >= obs_stat[l]).sum()) / (1 + len(nl))) if np.isfinite(obs_stat[l]) else None), "null_mean": float(nl.mean()), "n_valid_perms": int(len(nl)),
               "decay_ring1_minus_ring3": float(p1 - p3), "perm_p_decay": (float((1 + (nd >= (p1 - p3)).sum()) / (1 + len(nd))) if np.isfinite(p1 - p3) else None)}
for l in tgf_obs:
    tn = np.array([x for x in tgf_null[l] if np.isfinite(x)])
    summ[l].update({"tgf_set_mean_effect_ring12": tgf_obs[l], "tgf_perm_p_one_sided": float((1 + (tn >= tgf_obs[l]).sum()) / (1 + len(tn))),
                    "tgf_null_mean": float(tn.mean()), "tgf_ring_profile": tgf_prof[l], "tgf_by_section_rings": tgf_sec[l]})
# effect range for the TGF-b / stroma set: observed KO - KP mean over rings per section
(out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
