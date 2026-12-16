"""Numerical verification of the paper formulas implemented in orderDP.py.

Run:
    python cifar/verify_formula.py --out results/pytorch/verify_formula.json

Checks:
  1. Eq. (3): closed-form gamma_j weights from orderdp_gamma_weights().
  2. Eq. (5) / Appendix A.2: sum_j gamma_j / q == 1 (normalized weights).
  3. Eq. (7)-(10): Monte Carlo estimate of P((j) in Q_t) matches gamma_j.
  4. Theorem 1 / Eq. (4): the pruned subgradient estimator
         g_tilde = (1/q) * sum_{i in Q_t} g_i
     is an unbiased estimator of the surrogate gradient
         grad L_q(theta) = (1/q) * sum_{j=1}^n gamma_j * g_(j),
     while it is NOT unbiased for the full-data gradient grad L(theta)
     when q < s (illustrating the bias that Theorem 1 reinterprets via L_q).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orderDP.orderDP import normalized_surrogate_weights, orderdp_gamma_weights  # noqa: E402


def check_normalization() -> dict:
    rows = []
    for n, s, q in [(20, 10, 5), (50, 25, 15), (100, 50, 30), (200, 50, 20), (128, 64, 38)]:
        gamma = orderdp_gamma_weights(n, s, q)
        total = float(gamma.sum()) / q
        rows.append({
            "n": n, "s": s, "q": q,
            "sum_gamma": float(gamma.sum()),
            "sum_gamma_over_q": total,
            "abs_error_from_1": abs(total - 1.0),
            "gamma_first": float(gamma[0]),
            "gamma_last": float(gamma[-1]),
        })
    return {"checks": rows, "passed": all(r["abs_error_from_1"] < 1e-9 for r in rows)}


def check_monte_carlo(n=12, s=6, q=3, trials=20000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    # Fixed descending scores: rank j corresponds to index j-1.
    scores = np.arange(n, 0, -1, dtype=np.float64)
    hits = np.zeros(n, dtype=np.float64)
    for _ in range(trials):
        cand = rng.choice(n, size=s, replace=False)
        top = cand[np.argsort(-scores[cand])[:q]]
        hits[top] += 1
    mc = hits / trials
    gamma = orderdp_gamma_weights(n, s, q).numpy()
    max_abs = float(np.max(np.abs(mc - gamma)))
    l2 = float(np.sqrt(np.mean((mc - gamma) ** 2)))
    return {
        "n": n, "s": s, "q": q, "trials": trials,
        "gamma": gamma.tolist(),
        "monte_carlo_prob": mc.tolist(),
        "max_abs_error": max_abs,
        "rmse": l2,
        "passed": max_abs < 0.015,
    }


def check_unbiasedness(n=10, s=5, q=2, d=4, trials=50000, seed=1) -> dict:
    """Theorem 1: E[g_tilde] == grad L_q, and E[g_tilde] != grad L."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X = torch.tensor(rng.normal(size=(n, d)), dtype=torch.float64)
    y = torch.tensor(rng.normal(size=(n, 1)), dtype=torch.float64)
    w = torch.zeros(d, 1, dtype=torch.float64, requires_grad=True)

    def per_sample_grads():
        grads = []
        losses = []
        for i in range(n):
            pred = X[i:i + 1] @ w
            loss = 0.5 * (pred - y[i]) ** 2
            g = torch.autograd.grad(loss.sum(), w, retain_graph=True)[0].reshape(-1)
            grads.append(g.detach().clone())
            losses.append(float(loss.detach()))
        return torch.stack(grads), losses

    G, losses = per_sample_grads()
    order = sorted(range(n), key=lambda i: -losses[i])  # rank by descending loss
    G_sorted = G[order]
    gamma = orderdp_gamma_weights(n, s, q).to(torch.float64)
    Lq_grad = (gamma.reshape(-1, 1) * G_sorted).sum(dim=0) / q   # Eq. (3)-(4) surrogate gradient
    full_grad = G.mean(dim=0)                                     # Eq. (1) full gradient

    # Monte Carlo with randomized scores (fresh noise per trial) so the rank is
    # not always identical; sample scores = fixed losses + tiny tie-breaker.
    est = torch.zeros(d, dtype=torch.float64)
    est_sum = torch.zeros(d, dtype=torch.float64)
    for _ in range(trials):
        cand = rng.choice(n, size=s, replace=False)
        # score ordering uses fixed per-sample loss (Algorithm 1 line 5)
        top = cand[np.argsort(-np.array(losses)[cand])[:q]]
        g_tilde = G[top].mean(dim=0)
        est_sum += g_tilde
        est += g_tilde ** 2
    mean_est = est_sum / trials
    err_Lq = float((mean_est - Lq_grad).abs().max())
    err_full = float((mean_est - full_grad).abs().max())
    return {
        "n": n, "s": s, "q": q, "trials": trials,
        "grad_Lq": Lq_grad.tolist(),
        "grad_full_L": full_grad.tolist(),
        "mc_mean_g_tilde": mean_est.tolist(),
        "max_abs_err_vs_Lq": err_Lq,
        "max_abs_err_vs_full": err_full,
        "unbiased_for_Lq": err_Lq < 5e-3,
        "biased_for_full_L": err_full > 1e-3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pytorch/verify_formula.json")
    args = ap.parse_args()
    result = {
        "normalization": check_normalization(),
        "monte_carlo_selection_probability": check_monte_carlo(),
        "unbiasedness_theorem1": check_unbiasedness(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = (result["normalization"]["passed"] and result["monte_carlo_selection_probability"]["passed"]
          and result["unbiasedness_theorem1"]["unbiased_for_Lq"])
    print("ALL_FORMULA_CHECKS_PASSED" if ok else "SOME_CHECKS_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
