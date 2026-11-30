"""Fine-tune / LoRA / frozen-probe wrappers around the HF BERT Geneformer V1-10M."""

from __future__ import annotations

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from transformers import BertConfig, BertForSequenceClassification, BertModel

MODEL = "data/geneformer/Geneformer-V1-10M"


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _batches(tok, idx, bs):
    for i in range(0, len(idx), bs):
        t = torch.as_tensor(tok[idx[i : i + bs]], dtype=torch.long)
        yield t, (t != 0).long()


def make_model(mode: str, n_classes: int, seed: int, lora_r: int = 8):
    torch.manual_seed(seed)
    if mode == "scratch":
        m = BertForSequenceClassification(BertConfig.from_pretrained(MODEL, num_labels=n_classes))
    else:
        m = BertForSequenceClassification.from_pretrained(MODEL, num_labels=n_classes)
    if mode == "lora":
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, target_modules=["query", "value"],
                         modules_to_save=["classifier"], bias="none")
        m = get_peft_model(m, cfg)
    return m


def fit(mode, tok, y, n_classes, seed, epochs, lr, bs=32):
    dev = device()
    m = make_model(mode, n_classes, seed).to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    steps = epochs * int(np.ceil(len(y) / bs)); warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, max(0.0, (steps - k) / max(1, steps - warm))))
    yt = torch.as_tensor(y, dtype=torch.long)
    m.train()
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            t = torch.as_tensor(tok[b], dtype=torch.long, device=dev)
            loss = torch.nn.functional.cross_entropy(m(input_ids=t, attention_mask=(t != 0).long()).logits, yt[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m, n_train


@torch.no_grad()
def predict(m, tok, bs=128):
    dev = device(); out = []
    for t, a in _batches(tok, np.arange(len(tok)), bs):
        out.append(m(input_ids=t.to(dev), attention_mask=a.to(dev)).logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_frozen(tok, bs=128):
    """Mean-pooled last hidden state of the pretrained model (no training)."""
    dev = device()
    m = BertModel.from_pretrained(MODEL, add_pooling_layer=False).to(dev).eval()
    out = []
    for t, a in _batches(tok, np.arange(len(tok)), bs):
        h = m(input_ids=t.to(dev), attention_mask=a.to(dev)).last_hidden_state
        am = a.to(dev).unsqueeze(-1).float()
        out.append(((h * am).sum(1) / am.sum(1)).cpu().numpy())
    return np.concatenate(out)


def probe(E_train, y, E_test, seed):
    mu, sd = E_train.mean(0), E_train.std(0) + 1e-6
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed).fit((E_train - mu) / sd, y)
    return clf.predict((E_test - mu) / sd)
