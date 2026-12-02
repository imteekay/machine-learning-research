"""Load VirTues-M2 on CPU/MPS through the xformers shim and embed one multiplex crop."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import install_shim

REPO_COMMIT = "162168896433ca2d7217749bf5ae51bf8989a93c"  # bunnelab/virtues-m2, pinned
HF_REVISION = "v2"


def import_virtues(repo_dir: Path):
    install_shim()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from virtuesm2.models.virtuesm2_hf import VirTuesM2_HF
    from virtuesm2.utils.utils import load_marker_embedding_dict

    return VirTuesM2_HF, load_marker_embedding_dict


def patch_fp16_cast() -> None:
    """The tokenizer hard-codes `.to(float16)` on the ESM-2 rows (code: multiplex_tokenizer.py), which breaks float32
    inference off-CUDA. Re-compile forward_list with the cast following the activations' dtype instead."""
    import inspect
    import textwrap

    import virtuesm2.models.multiplex_tokenizer as mt

    src = textwrap.dedent(inspect.getsource(mt.MultiplexTokenizer.forward_list))
    assert "protein_emb = self.protein_emb[cat_channel_ids].to(dtype=torch.float16)" in src
    src = src.replace("self.protein_emb[cat_channel_ids].to(dtype=torch.float16)", "self.protein_emb[cat_channel_ids].to(dtype=cat_multiplex.dtype)")
    ns = dict(vars(mt))
    exec(src, ns)
    mt.MultiplexTokenizer.forward_list = ns["forward_list"]


def load_model(repo_dir: Path, device: str = "cpu"):
    VirTuesM2_HF, load_dict = import_virtues(repo_dir)
    patch_fp16_cast()
    emb_dir = str(repo_dir / "example_data" / "esm_embeddings")
    model = VirTuesM2_HF.from_pretrained("bunnelab/virtues-m2", marker_embedding_dir=emb_dir, revision=HF_REVISION)
    model = model.float().to(device).eval()  # float32: the shim path avoids fp16 kernels
    return model, load_dict(emb_dir)


def load_example_crop(repo_dir: Path, idx: int, dataset_csv: str = "gene_dict_lin2023high.csv"):
    """Example crop with normalised multiplex (C,H,W) in [0,1], marker names and UniProt ids."""
    ex = repo_dir / "example_data"
    mx = torch.tensor(np.load(ex / f"mx_example_crop_{idx}.npy")).float()
    names = pd.read_csv(ex / dataset_csv)
    keep = names["protein_id"].values != "Exclude"
    mx = mx[torch.tensor(keep)]
    return mx, names["name"].values[keep], names["protein_id"].values[keep]
