"""CIFAR-100-LT: a long-tailed version of CIFAR-100 (Cui et al., 2019).

Class c keeps n_c = round(500 * imbalance^(-c/99)) training images, so class 0 has 500 and
class 99 has 5 at imbalance 100 (about 10,847 images). The test set stays balanced (100 per
class). Classes are grouped the standard way: many-shot (>100 training images),
medium-shot (20-100) and few-shot (<20).
"""
from __future__ import annotations

import numpy as np


def lt_counts(n_classes: int = 100, n_max: int = 500, imbalance: float = 100.0) -> np.ndarray:
    c = np.arange(n_classes)
    return np.round(n_max * imbalance ** (-c / (n_classes - 1))).astype(int)


def lt_indices(targets: np.ndarray, imbalance: float = 100.0, seed: int = 0) -> np.ndarray:
    """Indices of a long-tailed subset of a balanced training set."""
    targets = np.asarray(targets)
    n_classes = int(targets.max()) + 1
    counts = lt_counts(n_classes, int(np.bincount(targets).min()), imbalance)
    rng = np.random.default_rng(seed)
    idx = [rng.permutation(np.flatnonzero(targets == c))[:counts[c]] for c in range(n_classes)]
    return np.sort(np.concatenate(idx))


def shot_bin(train_count: int) -> str:
    return "many" if train_count > 100 else ("medium" if train_count >= 20 else "few")


def load_cifar100(root: str):
    """Returns (train_images uint8 NHWC, train_labels, test_images, test_labels, class_names)."""
    from torchvision.datasets import CIFAR100
    tr = CIFAR100(root, train=True, download=True)
    te = CIFAR100(root, train=False, download=True)
    return tr.data, np.array(tr.targets), te.data, np.array(te.targets), tr.classes


def fake_cifar(n_classes: int = 4, per_class: int = 30, test_per_class: int = 6, seed: int = 0):
    """Tiny random stand-in with the same format, for tests."""
    rng = np.random.default_rng(seed)
    def make(k):
        y = np.repeat(np.arange(n_classes), k)
        x = rng.integers(0, 255, size=(len(y), 32, 32, 3), dtype=np.uint8)
        return x, y
    xtr, ytr = make(per_class)
    xte, yte = make(test_per_class)
    return xtr, ytr, xte, yte, [f"class{i}" for i in range(n_classes)]


# ---------------------------------------------------------------- CIFAR-10N (Wei et al., ICLR 2022)
CIFAR10N_URL = "https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt"


def load_cifar10n(root: str, noise: str = "worse"):
    """CIFAR-10 with real human label noise. Returns (train_images uint8 NHWC, noisy_labels,
    clean_labels, test_images, test_labels, class_names). noise: worse (~40% wrong), aggre (~9%),
    random1/2/3 (~17-18%). The CIFAR-10N file lists labels in torchvision's training order."""
    import urllib.request
    from pathlib import Path

    import torch
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(root, train=True, download=True)
    te = CIFAR10(root, train=False, download=True)
    f = Path(root) / "CIFAR-10_human.pt"
    if not f.exists():
        req = urllib.request.Request(CIFAR10N_URL, headers={"User-Agent": "Mozilla/5.0 laser-vision-research"})
        f.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    lab = torch.load(f, weights_only=False)
    key = {"worse": "worse_label", "aggre": "aggre_label", "random1": "random_label1",
           "random2": "random_label2", "random3": "random_label3"}[noise]
    clean, noisy = np.asarray(lab["clean_label"]).astype(int), np.asarray(lab[key]).astype(int)
    assert np.array_equal(clean, np.array(tr.targets)), "CIFAR-10N labels are not in torchvision order"
    return tr.data, noisy, clean, te.data, np.array(te.targets), tr.classes


def fake_noise(clean: np.ndarray, rate: float = 0.4, seed: int = 0) -> np.ndarray:
    """Tests only: replace a fraction of labels with a different random class."""
    rng = np.random.default_rng(seed)
    k = int(clean.max()) + 1
    noisy = clean.copy()
    flip = rng.random(len(clean)) < rate
    noisy[flip] = (clean[flip] + rng.integers(1, k, flip.sum())) % k
    return noisy
