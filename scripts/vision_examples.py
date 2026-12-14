"""Concrete, per-image examples for the slides and report (one picture per vision result).

  A. CIFAR-10N (known label noise): memorized mislabeled training images, with the top prediction of the
     fine-tuned model, LASER on one matrix, pretrained + top-16 of dW, and the epoch-2 checkpoint.
  B. CIFAR-100-LT (rare classes): few-shot test images right with full dW but wrong with top-64 of dW,
     and few-shot images fixed by shrink + logit adjustment (c and tau chosen on the select half).
Writes results/examples/*.png and results/examples/examples.txt.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F

from laser import cifar_lt, data, evaluate, models
from laser.edit import low_rank

ap = argparse.ArgumentParser()
ap.add_argument("--c10n", default=None)
ap.add_argument("--lt", default=None)
ap.add_argument("--data-root", default=None)
ap.add_argument("--laser", default="blocks.9.attn_out:0.01", help="matrix:rho for the LASER edit in part A")
ap.add_argument("--n-train", type=int, default=10000)
ap.add_argument("--n-show", type=int, default=4)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--out", default="results/examples")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = models.pick_device()
log = (out / "examples.txt").open("w")


def say(s=""):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def probs(model, G):
    return evaluate.logits(model, G, a.batch).float().softmax(1)


def pretrained_W(ck):
    pre = timm.create_model(ck["timm_name"], pretrained=True, num_classes=ck["num_classes"])
    W0 = {t.name: t.read(t.parameter().data).float().to(dev) for t in models._vit_targets(pre)}
    del pre
    return W0


def set_top_dw(T, W0, Wf, r):
    for n, t in T.items():
        U, S, Vh = torch.linalg.svd(Wf[n] - W0[n], full_matrices=False)
        t.write(t.parameter().data, W0[n] + (U[:, :r] * S[:r]) @ Vh[:r])


def restore(T, Wf):
    for n, t in T.items():
        t.write(t.parameter().data, Wf[n])


def panel(img_hwc, title, lines, path):
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(6.4, 2.4), gridspec_kw=dict(width_ratios=[1, 1.9]))
    ax.imshow(img_hwc, interpolation="nearest")
    ax.axis("off")
    tx.axis("off")
    tx.text(0, 1, title, fontsize=11, fontweight="bold", va="top")
    for i, s in enumerate(lines):
        tx.text(0, 0.80 - i * 0.16, s, fontsize=9.5, va="top", family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fmt(P, i, names):
    k = int(P[i].argmax())
    return f"{names[k]} ({P[i, k] * 100:.0f}%)"


if a.c10n:
    root = Path(a.c10n).expanduser()
    lab = np.load(root / "train_labels.npz")
    noisy_all, clean_all = lab["noisy"], lab["clean"]
    xtr = cifar_lt.load_cifar10n(str(Path(a.data_root or "~/data/laser-vision/cifar10").expanduser()),
                                 str(lab["noise"]))[0]
    names = json.loads((root / "test" / "meta.json").read_text())["classes"]
    idx = np.sort(np.random.default_rng(0).permutation(len(clean_all))[:a.n_train])
    noisy, clean = noisy_all[idx], clean_all[idx]
    b = models.load_checkpoint(str(root / "model.pt"), dev)
    size = b.preprocess.size
    x = torch.from_numpy(xtr[idx]).permute(0, 3, 1, 2).float()
    imgs = torch.cat([F.interpolate(x[i:i + 1000], size=(size, size), mode="bilinear", align_corners=False)
                      for i in range(0, len(x), 1000)]).round().clamp(0, 255).byte().numpy()
    G = evaluate.GPUImages(imgs, b.preprocess.mean, b.preprocess.std, dev)
    T = {t.name: t for t in b.targets}
    Wf = {n: t.read(t.parameter().data).float().clone() for n, t in T.items()}
    W0 = pretrained_W(torch.load(root / "model.pt", map_location="cpu", weights_only=False))
    P = {"fine-tuned": probs(b.model, G)}
    mat, rho = a.laser.split(":")
    T[mat].write(T[mat].parameter().data, low_rank(Wf[mat], float(rho), "top"))
    P[f"LASER {mat} rho {rho}"] = probs(b.model, G)
    restore(T, Wf)
    set_top_dw(T, W0, Wf, 16)
    P["pretrained + top-16 dW"] = probs(b.model, G)
    restore(T, Wf)
    e2 = root / "model_epoch2.pt"
    if e2.exists():
        P["epoch 2 checkpoint"] = probs(models.load_checkpoint(str(e2), dev).model, G)
    P = {k: v.numpy() for k, v in P.items()}
    pred = {k: v.argmax(1) for k, v in P.items()}
    keys = list(P)
    memorized = (noisy != clean) & (pred["fine-tuned"] == noisy)
    lz, dw = keys[1], keys[2]
    typical = np.flatnonzero(memorized & (pred[lz] == noisy) & (pred[dw] == clean))
    say(f"A. CIFAR-10N ({len(idx)} training images, {memorized.sum()} memorized wrong labels)")
    for k in keys[1:]:
        say(f"   {k:32s} flips {np.mean(pred[k][memorized] == clean[memorized]) * 100:5.1f}% back to the true class")
    say(f"   typical case (LASER keeps the wrong label, top-16 dW fixes it): {len(typical)} images")
    order = typical[np.argsort(-P['fine-tuned'][typical, noisy[typical]])][:a.n_show]
    for j, i in enumerate(order):
        lines = [f"trained on : {names[noisy[i]]}  (wrong)", f"true class : {names[clean[i]]}"]
        lines += [f"{k[:22]:22s} -> {fmt(P[k], i, names)}" for k in keys]
        say(f"   image #{idx[i]}: " + " | ".join(lines))
        panel(xtr[idx[i]], f"CIFAR-10N training image #{idx[i]}", lines, out / f"c10n_example{j + 1}.png")
    del b, G
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if a.lt:
    root = Path(a.lt).expanduser()
    imgs, y, meta = data.load_prepared(str(root / "test"), "all")
    sp = json.loads((root / "test" / "splits.json").read_text())
    sel, rep = np.array(sp["select"]), np.array(sp["report"])
    names, counts = meta["classes"], np.array(meta["train_counts"], dtype=float)
    bins = np.array([cifar_lt.shot_bin(c) for c in counts])[y]
    log_prior = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32)
    b = models.load_checkpoint(str(root / "model.pt"), dev)
    G = evaluate.GPUImages(imgs, b.preprocess.mean, b.preprocess.std, dev)
    T = {t.name: t for t in b.targets}
    Wf = {n: t.read(t.parameter().data).float().clone() for n, t in T.items()}
    W0 = pretrained_W(torch.load(root / "model.pt", map_location="cpu", weights_only=False))
    lg_full = evaluate.logits(b.model, G, a.batch).float()
    set_top_dw(T, W0, Wf, 64)
    lg_top = evaluate.logits(b.model, G, a.batch).float()
    best = (-1, None, None, None)
    for c in (0.6, 0.7, 0.8, 0.9, 1.0):
        for n, t in T.items():
            t.write(t.parameter().data, W0[n] + c * (Wf[n] - W0[n]))
        lg = evaluate.logits(b.model, G, a.batch).float()
        for tau in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            acc = ((lg - tau * log_prior).argmax(1).numpy()[sel] == y[sel]).mean()
            if acc > best[0]:
                best = (acc, c, tau, lg - tau * log_prior)
    restore(T, Wf)
    _, c, tau, lg_fix = best
    P = {"full fine-tune": lg_full.softmax(1), "pretrained + top-64 dW": lg_top.softmax(1),
         f"shrink {c} + logit adj tau {tau}": lg_fix.softmax(1)}
    P = {k: v.numpy() for k, v in P.items()}
    pred = {k: v.argmax(1) for k, v in P.items()}
    keys = list(P)
    few = bins == "few"
    say("\nB. CIFAR-100-LT test set (report half accuracy, all / few-shot)")
    for k in keys:
        ok = pred[k] == y
        say(f"   {k:34s} {ok[rep].mean() * 100:5.1f} / {ok[rep][few[rep]].mean() * 100:5.1f}")

    def show(mask, tag, title):
        cand = np.intersect1d(np.flatnonzero(mask), rep)
        say(f"   {title}: {len(cand)} few-shot report images")
        conf = P[keys[0]][cand, y[cand]] if tag == "tail" else P[keys[2]][cand, y[cand]]
        for j, i in enumerate(cand[np.argsort(-conf)][:a.n_show]):
            lines = [f"true class : {names[y[i]]}  ({int(counts[y[i]])} training images)"]
            lines += [f"{k[:24]:24s} -> {fmt(P[k], i, names)}" for k in keys]
            say(f"   test image #{i}: " + " | ".join(lines))
            panel(np.asarray(imgs[i]).transpose(1, 2, 0), f"CIFAR-100-LT test image #{i}", lines,
                  out / f"lt_{tag}_example{j + 1}.png")

    show(few & (pred[keys[0]] == y) & (pred[keys[1]] != y), "tail",
         "rare class right with full dW, wrong with only its top-64 directions")
    show(few & (pred[keys[0]] != y) & (pred[keys[2]] == y), "fix",
         "rare class wrong after fine-tuning, fixed by shrink + logit adjustment")

say("\nEXAMPLES_OK " + str(out))
