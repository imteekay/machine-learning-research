"""Finite-difference check of the hand-written backward pass (full model, with logQ and masking)."""
import numpy as np
from twotower import Tower, loss_and_grad


def full_loss(ut, it, batch, logq, tau):
    U, _ = ut.forward(batch["u"], batch["uc"])
    V, _ = it.forward(batch["i"], batch["ic"])
    return loss_and_grad(U, V, batch["i"], logq, tau)[0]


def test_grad_check():
    rng = np.random.RandomState(0)
    ut, it = Tower(20, 3, 6, rng), Tower(15, 3, 6, rng)
    B = 12
    batch = {"u": rng.randint(0, 20, B), "uc": rng.randint(0, 3, B),
             "i": rng.randint(0, 5, B), "ic": rng.randint(0, 3, B)}   # few items -> accidental hits
    assert ((batch["i"][:, None] == batch["i"][None, :]).sum() > B)     # masking is exercised
    logq = rng.randn(B) * 0.5
    tau = 0.3
    U, cu = ut.forward(batch["u"], batch["uc"])
    V, ci = it.forward(batch["i"], batch["ic"])
    _, dU, dV = loss_and_grad(U, V, batch["i"], logq, tau)
    grads = {"u": ut.backward(dU, cu), "i": it.backward(dV, ci)}
    worst = 0.0
    for name, tower in (("u", ut), ("i", it)):
        for k, arr in tower.p.items():
            g = grads[name][k]
            flat = arr.ravel()
            for idx in rng.choice(flat.size, min(12, flat.size), replace=False):
                old = flat[idx]; eps = 1e-6
                flat[idx] = old + eps; lp = full_loss(ut, it, batch, logq, tau)
                flat[idx] = old - eps; lm = full_loss(ut, it, batch, logq, tau)
                flat[idx] = old
                num = (lp - lm) / (2 * eps)
                ana = g.ravel()[idx]
                worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-8))
    assert worst < 1e-5, worst


def test_logq_none_equals_zero():
    rng = np.random.RandomState(1)
    U = rng.randn(8, 4); V = rng.randn(8, 4); ids = np.arange(8)
    a = loss_and_grad(U, V, ids, None, 0.5)[0]
    b = loss_and_grad(U, V, ids, np.zeros(8), 0.5)[0]
    c = loss_and_grad(U, V, ids, np.full(8, 3.0), 0.5)[0]   # constant shift is softmax-invariant
    assert abs(a - b) < 1e-12 and abs(a - c) < 1e-9


if __name__ == "__main__":
    test_grad_check(); test_logq_none_equals_zero(); print("ok")
