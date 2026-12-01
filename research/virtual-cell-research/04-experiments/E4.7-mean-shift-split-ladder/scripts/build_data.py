"""Stream a subset of Tahoe-100M shards and build log-normalised pseudobulk per (sample, cell line) on a 3,000-gene panel.
Keeps the 5 uM samples and the DMSO controls only. Output: data/pseudobulk.npz, data/units.parquet, data/drugs.parquet."""
import ast, os, sys, time, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download as dl

REPO = "tahoebio/Tahoe-100M"; NSH = 3388; STEP = 8; NPANEL = 3000; WORKERS = 4
root = Path(__file__).resolve().parents[1]; data = root / "data"; tmp = data / "tmp"; data.mkdir(exist_ok=True); tmp.mkdir(exist_ok=True)
cols = ["genes", "expressions", "sample", "cell_line_id"]

def meta():
    s = pd.read_parquet(dl(REPO, "metadata/sample_metadata.parquet", repo_type="dataset"))
    s["conc"] = s.drugname_drugconc.map(lambda x: ast.literal_eval(x)[0][1] if len(ast.literal_eval(x)) == 1 else -1.0)
    s["is_ctrl"] = s.drug.str.contains("DMSO", case=False)
    keep = s[(s.conc == 5.0) | s.is_ctrl]
    return s, keep

def get_shard(i):
    p = dl(REPO, f"data/train-{i:05d}-of-{NSH:05d}.parquet", repo_type="dataset", local_dir=tmp)
    return pq.read_table(p, columns=cols), p

def panel():
    f = data / "panel.json"
    if f.exists(): return json.loads(f.read_text())
    tb, p = get_shard(0); g = tb["genes"].combine_chunks(); e = tb["expressions"].combine_chunks()
    fg, fe = g.values.to_numpy(), e.values.to_numpy(); ok = fe > 0
    det = np.bincount(fg[ok], minlength=int(fg.max()) + 1)
    top = np.argsort(-det)[:NPANEL]; top = np.sort(top[det[top] > 0]).tolist()
    f.write_text(json.dumps(top)); os.remove(p); return top

def work(args):
    shards, pan, keep_samples, lines = args
    cmap = np.full(70000, -1, np.int32); cmap[pan] = np.arange(len(pan))
    smp_ix = {s: i for i, s in enumerate(keep_samples)}; ln_ix = {l: i for i, l in enumerate(lines)}
    acc = np.zeros((len(keep_samples) * len(lines), len(pan)), np.float32); cnt = np.zeros(acc.shape[0], np.int32)
    for si in shards:
        for attempt in range(3):
            try: tb, p = get_shard(si); break
            except Exception as ex:
                time.sleep(5)
                if attempt == 2: print("FAILED shard", si, ex, flush=True); tb = None
        if tb is None: continue
        g = tb["genes"].combine_chunks(); e = tb["expressions"].combine_chunks(); off = g.offsets.to_numpy()
        fg, fe = g.values.to_numpy(), e.values.to_numpy()
        sm, cl = tb["sample"].to_pylist(), tb["cell_line_id"].to_pylist()
        for r in range(len(sm)):
            si_ = smp_ix.get(sm[r]); li = ln_ix.get(cl[r])
            if si_ is None or li is None: continue
            a, b = off[r], off[r + 1]; x, gg = fe[a:b], fg[a:b]; m = x > 0
            x, gg = x[m], gg[m]; tot = x.sum()
            if tot <= 0: continue
            c = cmap[gg]; v = c >= 0; k = si_ * len(lines) + li
            acc[k, c[v]] += np.log1p(x[v] * 1e4 / tot); cnt[k] += 1
        os.remove(p); print("done", si, flush=True)
    return acc, cnt

if __name__ == "__main__":
    s, keep = meta(); keep_samples = keep["sample"].tolist()
    cl = pd.read_parquet(dl(REPO, "metadata/cell_line_metadata.parquet", repo_type="dataset"))
    lines = sorted(cl.Cell_ID_Cellosaur.unique().tolist()); name = cl.drop_duplicates("Cell_ID_Cellosaur").set_index("Cell_ID_Cellosaur").cell_name
    pan = panel(); print("panel", len(pan), "samples", len(keep_samples), "lines", len(lines), flush=True)
    shards = list(range(0, NSH, STEP)); chunks = [shards[i::WORKERS] for i in range(WORKERS)]; t0 = time.time()
    with Pool(WORKERS) as pool: outs = pool.map(work, [(c, pan, keep_samples, lines) for c in chunks])
    acc = sum(o[0] for o in outs); cnt = sum(o[1] for o in outs); print("streamed", len(shards), "shards in", round(time.time() - t0), "s", flush=True)
    gm = pd.read_parquet(dl(REPO, "metadata/gene_metadata.parquet", repo_type="dataset")).set_index("token_id")
    genes = gm.loc[pan, "gene_symbol"].tolist()
    ix = np.nonzero(cnt > 0)[0]; X = (acc[ix] / cnt[ix, None]).astype(np.float32)
    units = pd.DataFrame({"sample": [keep_samples[i // len(lines)] for i in ix], "cell_line": [lines[i % len(lines)] for i in ix], "n_cells": cnt[ix]})
    units = units.merge(s[["sample", "drug", "plate", "is_ctrl"]], on="sample")
    units["cell_name"] = units.cell_line.map(name)
    np.savez(data / "pseudobulk.npz", X=X, genes=np.array(genes))
    units.to_parquet(data / "units.parquet")
    pd.read_parquet(dl(REPO, "metadata/drug_metadata.parquet", repo_type="dataset")).to_parquet(data / "drugs.parquet")
    print("saved", X.shape, "units", len(units), "median cells", int(units.n_cells.median()), flush=True)
