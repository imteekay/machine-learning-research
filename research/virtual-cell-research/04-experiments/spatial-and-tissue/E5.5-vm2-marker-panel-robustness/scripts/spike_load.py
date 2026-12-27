import sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from panelrobust_mini.model import load_model, load_example_crop

repo = ROOT / "data" / "virtues-m2"
t = time.time(); model, emb = load_model(repo); print("loaded", round(time.time() - t, 1), "s")
mx, names, uids = load_example_crop(repo, 1)
print("crop", tuple(mx.shape), "markers", len(names))
idx = torch.tensor([emb[u] for u in uids]).unsqueeze(0)
q99 = mx.flatten(1).quantile(0.99, dim=1).clamp(min=1e-6)
mx = (mx.clamp(min=0).minimum(q99.view(-1, 1, 1)) / q99.view(-1, 1, 1))
t = time.time()
with torch.inference_mode():
    out = model.forward_features(mx.unsqueeze(0), [None], idx)
print("fwd", round(time.time() - t, 1), "s", {k: tuple(v.shape) for k, v in out.items() if hasattr(v, "shape")})
