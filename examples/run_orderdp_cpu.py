"""CPU-friendly training demo for OrderDP vs full-data vs SC-OrderDP.

Examples:
    python examples/run_orderdp_cpu.py --dataset cifar10 --method full \
        --epochs 3 --train-size 4000 --out results/pytorch/cifar10_full.json
    python examples/run_orderdp_cpu.py --dataset cifar10 --method orderdp \
        --epochs 3 --train-size 4000 --random-len-ratio 0.5 --top-q-ratio 0.6 \
        --out results/pytorch/cifar10_orderdp.json
    python examples/run_orderdp_cpu.py --dataset imbalanced --method sc_orderdp \
        --epochs 12 --train-size 3000 --out results/pytorch/imbalanced_sc.json

The script runs entirely on CPU so it can be executed on a laptop without GPU.
When CIFAR-10 has not been downloaded it falls back to the synthetic imbalanced
dataset so that the demo is always runnable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cifar"))
from orderDP.orderDP import OrderDP, normalized_surrogate_weights  # noqa: E402
from orderDP.sc_orderdp import SC_OrderDP, SCConfig  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# Small models
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
class SubsetWithLabels(Dataset):
    """Wrapper that carries integer labels (needed by SC_OrderDP)."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]]


def load_cifar10(data_dir: str, train_size: int, test_size: int, seed: int):
    import torchvision
    from torchvision import transforms

    stats = ((0.5074, 0.4867, 0.4411), (0.2011, 0.1987, 0.2025))
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*stats)])
    train_full = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
    test_full = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)
    rng = np.random.default_rng(seed)
    # Stratified subsampling so every class is represented in the small subset.
    targets = np.array(train_full.targets)
    train_idx = []
    per_class = max(1, train_size // 10)
    for c in range(10):
        cls_idx = np.where(targets == c)[0]
        train_idx.extend(rng.choice(cls_idx, size=min(per_class, len(cls_idx)), replace=False).tolist())
    test_targets = np.array(test_full.targets)
    test_idx = []
    per_class_test = max(1, test_size // 10)
    for c in range(10):
        cls_idx = np.where(test_targets == c)[0]
        test_idx.extend(rng.choice(cls_idx, size=min(per_class_test, len(cls_idx)), replace=False).tolist())
    train_set = SubsetWithLabels(train_full, train_idx)
    test_set = SubsetWithLabels(test_full, test_idx)
    labels = torch.tensor([train_full.targets[i] for i in train_idx], dtype=torch.long)
    return train_set, test_set, labels, 10


def make_imbalanced(num_classes=4, n_total=3000, imbalance=12.0, dim=32, seed=0,
                    center_scale=0.45, noise_scale=1.0):
    """Synthetic imbalanced Gaussian classification task.

    Class 0..C-1 have exponentially decreasing sizes (minority class has
    n_total/(imbalance...) samples). Overlapping clusters make the minority
    classes easy to under-fit if globally ranked by loss.
    """
    rng = np.random.default_rng(seed)
    weights = np.array([imbalance ** (-c / (num_classes - 1)) for c in range(num_classes)])
    counts = np.maximum(80, (weights / weights.sum() * n_total).astype(int))
    xs, ys = [], []
    centers = rng.normal(0, center_scale, size=(num_classes, dim))
    for c in range(num_classes):
        x = rng.normal(loc=centers[c], scale=noise_scale, size=(counts[c], dim)).astype(np.float32)
        y = np.full(counts[c], c, dtype=np.int64)
        xs.append(x); ys.append(y)
    X = np.concatenate(xs); Y = np.concatenate(ys)
    perm = rng.permutation(len(Y))
    split = int(0.8 * len(Y))
    tr, te = perm[:split], perm[split:]
    train = TensorDataset(torch.tensor(X[tr]), torch.tensor(Y[tr]))
    test = TensorDataset(torch.tensor(X[te]), torch.tensor(Y[te]))
    labels = torch.tensor(Y[tr], dtype=torch.long)
    return train, test, labels, num_classes, counts


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class_correct = {}
    per_class_total = {}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            for c in y.unique().tolist():
                m = y == c
                per_class_total[c] = per_class_total.get(c, 0) + int(m.sum())
                per_class_correct[c] = per_class_correct.get(c, 0) + int((pred[m] == c).sum())
    per_class_acc = {
        str(c): per_class_correct.get(c, 0) / max(1, per_class_total[c]) for c in sorted(per_class_total)
    }
    worst = min(per_class_acc.values()) if per_class_acc else 0.0
    return correct / max(1, total), per_class_acc, worst


def train(args):
    set_seed(args.seed)
    device = torch.device("cpu")
    t0 = time.time()
    if args.dataset == "cifar10":
        try:
            train_set, test_set, labels, num_classes = load_cifar10(
                args.data_dir, args.train_size, args.test_size, args.seed)
            in_dim = None
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] CIFAR-10 unavailable ({exc}); falling back to synthetic imbalanced dataset")
            train_set, test_set, labels, num_classes, counts = make_imbalanced(
                n_total=args.train_size, seed=args.seed, imbalance=args.imbalance)
            args.dataset = "imbalanced"
            in_dim = 32
    else:
        train_set, test_set, labels, num_classes, counts = make_imbalanced(
            n_total=args.train_size, seed=args.seed, imbalance=args.imbalance)
        in_dim = 32
        print("class counts:", counts.tolist())

    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)

    # ----- dataset wrapper selection
    wrapped = None
    method = args.method
    if method == "orderdp":
        wrapped = OrderDP(train_set, args.epochs, random_len_ratio=args.random_len_ratio,
                          top_q_ratio=args.top_q_ratio, delta=args.delta)
        train_loader = DataLoader(wrapped, batch_size=args.batch_size, shuffle=False,
                                  sampler=wrapped.sampler, num_workers=0)
    elif method == "sc_orderdp":
        cfg = SCConfig(
            num_epochs=args.epochs, random_len_ratio=args.random_len_ratio,
            top_q_ratio=args.top_q_ratio, delta=args.delta,
            use_class_stratified=not args.no_class, use_staleness=not args.no_staleness,
            use_adaptive=args.adaptive, stale_window=args.stale_window,
            staleness_beta=args.staleness_beta,
        )
        wrapped = SC_OrderDP(train_set, labels, cfg)
        train_loader = DataLoader(wrapped, batch_size=args.batch_size, shuffle=False,
                                  sampler=wrapped.sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # ----- model, optimizer, loss
    if args.dataset == "cifar10":
        model = SmallCNN(num_classes).to(device)
    else:
        model = MLP(32, 128, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[info] method={method} dataset={args.dataset} params={n_params} "
          f"train={len(train_set)} test={len(test_set)} epochs={args.epochs} batch={args.batch_size}")

    history = []
    best_worst = 0.0
    for epoch in range(args.epochs):
        model.train()
        ep_start = time.time()
        seen = 0
        loss_sum = 0.0
        grad_norms = []
        for blobs in train_loader:
            inputs, targets = blobs[0], blobs[1]
            seen += inputs.size(0)
            optimizer.zero_grad()
            outputs = model(inputs)
            losses = criterion(outputs, targets)
            if wrapped is not None:
                loss = wrapped.update(losses)
            else:
                loss = losses.mean()
            loss.backward()
            gn = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    gn += float((p.grad.data ** 2).sum())
            grad_norms.append(gn ** 0.5)
            optimizer.step()
            loss_sum += float(loss.item()) * inputs.size(0)
        scheduler.step()
        epoch_grad = float(np.mean(grad_norms)) if grad_norms else 0.0
        if isinstance(wrapped, SC_OrderDP):
            wrapped.observe_gradient(epoch_grad, epoch)
        acc, per_class, worst = evaluate(model, test_loader, device)
        # cheap forward-only refresh for stale unselected samples (F2)
        refreshed = 0
        if isinstance(wrapped, SC_OrderDP) and wrapped.cfg.use_staleness:
            cand_idx = wrapped._cheap_refresh_stale()
            if cand_idx:
                model.eval()
                sub_inputs = torch.stack([train_set[i][0] for i in cand_idx])
                sub_targets = torch.tensor([int(train_set[i][1]) for i in cand_idx], dtype=torch.long)
                with torch.no_grad():
                    sub_losses = criterion(model(sub_inputs), sub_targets)
                wrapped.refresh_scores(cand_idx, sub_losses)
                refreshed = len(cand_idx)
        rec = {
            "epoch": epoch,
            "train_seen": seen,
            "train_loss": loss_sum / max(1, seen),
            "grad_norm": epoch_grad,
            "test_acc": acc,
            "worst_class_acc": worst,
            "per_class_acc": per_class,
            "refreshed_stale_samples": refreshed,
            "time_sec": time.time() - ep_start,
        }
        if isinstance(wrapped, SC_OrderDP):
            rec["prune_ratio"] = 1.0 - (wrapped.ratios[-1]["selected"] / max(1, wrapped.total)) if wrapped.ratios else 0.0
            rec["mean_age_after"] = wrapped.ratios[-1]["mean_age_after"] if wrapped.ratios else 0.0
        history.append(rec)
        best_worst = max(best_worst, worst)
        print(f"[epoch {epoch}] seen={seen} acc={acc:.4f} worst={worst:.4f} "
              f"loss={rec['train_loss']:.4f} grad_norm={epoch_grad:.3f} "
              f"time={rec['time_sec']:.1f}s"
              + (f" prune={rec.get('prune_ratio', 0):.2f}" if isinstance(wrapped, SC_OrderDP) else ""))

    elapsed = time.time() - t0
    processed = sum(h["train_seen"] for h in history)
    result = {
        "method": method,
        "dataset": args.dataset,
        "args": vars(args),
        "params": n_params,
        "elapsed_sec": elapsed,
        "total_samples_processed": processed,
        "history": history,
        "final_test_acc": history[-1]["test_acc"],
        "final_worst_class_acc": history[-1]["worst_class_acc"],
        "best_worst_class_acc": best_worst,
    }
    if isinstance(wrapped, OrderDP):
        result["pruned_forwards"] = wrapped.get_pruned_count()
        result["mean_surrogate_weight_sum"] = float(
            normalized_surrogate_weights(len(train_set), wrapped.random_len, wrapped.top_q).sum() / wrapped.top_q
        ) if wrapped.random_len <= 20000 else None
    if isinstance(wrapped, SC_OrderDP):
        result["pruned_forwards"] = wrapped.get_pruned_count()
        result["controller_log"] = wrapped.controller_log
        result["selection_log"] = wrapped.ratios
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print("saved:", args.out)
    print(f"FINAL method={method} dataset={args.dataset} acc={result['final_test_acc']:.4f} "
          f"worst={result['final_worst_class_acc']:.4f} elapsed={elapsed:.1f}s")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "imbalanced"], default="cifar10")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "..", "data"))
    ap.add_argument("--method", choices=["full", "orderdp", "sc_orderdp"], default="orderdp")
    ap.add_argument("--train-size", type=int, default=2000)
    ap.add_argument("--test-size", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--random-len-ratio", type=float, default=0.5)
    ap.add_argument("--top-q-ratio", type=float, default=0.6)
    ap.add_argument("--delta", type=float, default=0.875)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imbalance", type=float, default=12.0)
    ap.add_argument("--stale-window", type=int, default=3)
    ap.add_argument("--staleness-beta", type=float, default=0.5)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--no-class", action="store_true", help="disable class-stratified selection")
    ap.add_argument("--no-staleness", action="store_true", help="disable staleness features")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
