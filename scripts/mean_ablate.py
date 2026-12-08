"""Are the strongest MLP directions a constant bias? Zero-ablation vs mean-ablation (staff suggestion).

Midterm finding: removing the few strongest directions of a block's MLP INPUT matrix (fc1) collapses
ImageNet accuracy, but removing them from the MLP OUTPUT matrix (fc2) costs almost nothing. One
explanation: fc2's strongest directions write a large, nearly input-independent vector (like a bias;
cf. "massive activations" and ViT register tokens). LayerNorm only subtracts each token's own mean
across features, so it does not remove such a vector, and zero-ablation is the wrong test.

For each MLP matrix W (fc1 = mlp_in, fc2 = mlp_out) and each k, with W_k = its top-k SVD part:
  zero       y = W x - W_k x                       (the LASER-style removal)
  mean       y = W x - W_k x + W_k mu              (mu = average input over all images and tokens)
  pos_mean   y = W x - W_k x + W_k mu[token pos]   (average input at that token position: CLS vs patches)
If mean-ablation recovers what zero-ablation loses, the top directions only carry a constant.
Also reports how constant the top-k output is: const_share = ||W_k mu||^2 / E||W_k x||^2
(1 = the same vector for every input; 0 = purely input-dependent), and the same per token position.

Statistics come from --stat-split (select half); accuracy is measured on --eval-split (report half).

  python scripts/mean_ablate.py --model vit_b16 --data $DATA/s224_c0.9_bicubic --out results/mean_ablate
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from laser import data, evaluate, models
from laser.cache import autocast

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="vit_b16")
ap.add_argument("--data", required=True)
ap.add_argument("--stat-split", default="select")
ap.add_argument("--stat-limit", type=int, default=5000)
ap.add_argument("--eval-split", default="report")
ap.add_argument("--eval-limit", type=int, default=None)
ap.add_argument("--ks", default="1,3,7,16")
ap.add_argument("--blocks", default=None, help="comma list; default all")
ap.add_argument("--mtypes", default="mlp_in,mlp_out")
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = models.pick_device()
torch.manual_seed(0)

b = models.load(a.model, device=dev)
model = b.model.eval()
blocks = {int(x) for x in a.blocks.split(",")} if a.blocks else None
mods = {t.name: t for t in b.targets if t.mtype in a.mtypes.split(",") and (blocks is None or t.layer in blocks)}
ks = [int(k) for k in a.ks.split(",")]


def gpu(split, limit):
    im, y, _ = data.load_prepared(str(Path(a.data).expanduser()), split, limit)
    return evaluate.GPUImages(im, b.preprocess.mean, b.preprocess.std, dev), y


# ---- pass 1: input statistics of every chosen matrix (mean, per-position mean, second moment)
G_stat, _ = gpu(a.stat_split, a.stat_limit)
st = {}


def stat_hook(name):
    def f(mod, inp):
      with torch.autocast(device_type=torch.device(dev).type, enabled=False):   # keep statistics in fp32
        x = inp[0].detach().float()          # (B, T, d_in)
        s = st.setdefault(name, dict(n=0, sum=0, pos=0, M=0))
        flat = x.reshape(-1, x.shape[-1])
        s["n"] += x.shape[0]
        s["sum"] = s["sum"] + flat.sum(0)
        s["pos"] = s["pos"] + x.sum(0)
        s["M"] = s["M"] + flat.T @ flat
    return f


hs = [t.module.register_forward_pre_hook(stat_hook(n)) for n, t in mods.items()]
with torch.no_grad(), autocast(torch.device(dev), True):
    for xb in G_stat.batches(a.batch):
        model(xb)
for h in hs:
    h.remove()
del G_stat
P = {}
for n, t in mods.items():
    s = st[n]
    T = s["pos"].shape[0]
    mu, mu_pos, M = (s["sum"] / (s["n"] * T)).float(), (s["pos"] / s["n"]).float(), (s["M"] / (s["n"] * T)).float()
    W = t.read(t.parameter().data).float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    P[n] = dict(mu=mu, mu_pos=mu_pos, U=U, S=S, Vh=Vh)
    st[n] = dict(M=M)
print(f"input statistics from {a.stat_limit} {a.stat_split} images; {len(mods)} matrices", flush=True)

rows = []
for n, t in mods.items():
    p, M = P[n], st[n]["M"]
    for k in ks:
        Vk, Sk = p["Vh"][:k], p["S"][:k]
        total = float((Sk ** 2 * torch.einsum("id,de,ie->i", Vk.float(), M.float(), Vk.float())).sum())
        const = float((Sk ** 2 * (Vk @ p["mu"]) ** 2).sum())
        pos = float((Sk ** 2 * ((p["mu_pos"] @ Vk.T) ** 2).mean(0)).sum())
        rows.append(dict(target=n, layer=t.layer, mtype=t.mtype, k=k, const_share=const / total, pos_const_share=pos / total))
shares = pd.DataFrame(rows)
del st

# ---- pass 2: accuracy with each ablation, via a forward hook on the matrix's module
G, y = gpu(a.eval_split, a.eval_limit)
state = dict(on=None)


def ablate_hook(name):
    def f(mod, inp, out):
        if state["on"] is None or state["on"][0] != name:
            return out
        _, k, kind = state["on"]
        p = P[name]
        x = inp[0].float()
        proj = (x @ p["Vh"][:k].T) * p["S"][:k]                 # (B, T, k)
        y_ = out.float() - proj @ p["U"][:, :k].T
        if kind == "mean":
            y_ = y_ + (p["U"][:, :k] * p["S"][:k]) @ (p["Vh"][:k] @ p["mu"])
        elif kind == "pos_mean":
            y_ = y_ + ((p["mu_pos"] @ p["Vh"][:k].T) * p["S"][:k]) @ p["U"][:, :k].T
        return y_.to(out.dtype)
    return f


hs = [t.module.register_forward_hook(ablate_hook(n)) for n, t in mods.items()]


def acc():
    return float((evaluate.logits(model, G, a.batch).argmax(1).numpy() == y).mean() * 100)


base = acc()
print(f"unedited {a.eval_split} accuracy {base:.2f}", flush=True)
res = []
for n, t in mods.items():
    for k in ks:
        r = dict(target=n, layer=t.layer, mtype=t.mtype, k=k)
        for kind in ("zero", "mean", "pos_mean"):
            state["on"] = (n, k, kind)
            r[kind] = acc()
        state["on"] = None
        res.append(r)
        print(f"{n:18s} k={k:3d}  zero {r['zero']:6.2f}  mean {r['mean']:6.2f}  pos_mean {r['pos_mean']:6.2f}", flush=True)
        pd.DataFrame(res).to_csv(f"{a.out}.csv", index=False)
for h in hs:
    h.remove()

df = pd.DataFrame(res).merge(shares, on=["target", "layer", "mtype", "k"])
df["unedited"] = base
df["recovered_by_mean"] = (df["mean"] - df["zero"]) / (base - df["zero"]).where(base - df["zero"] > 0.5)
df.to_csv(f"{a.out}.csv", index=False)
pd.set_option("display.width", 200)
print(f"\nAccuracy (%, {a.eval_split} half; unedited {base:.2f}) after removing the top-k directions of one matrix.")
print("zero = removed; mean = replaced by their average output; pos_mean = average output at that token position.")
print("const_share = share of the top-k output that is the same constant vector for every input (pos_ = per position).\n")
for k in ks:
    print(f"k = {k}:")
    print(df[df.k == k].pivot_table(index="layer", columns="mtype",
                                     values=["zero", "mean", "pos_mean", "const_share"]).round(2).to_string())
    print()
g = df.groupby(["mtype", "k"])[["zero", "mean", "pos_mean", "const_share", "pos_const_share"]].mean().round(3)
print("Mean over blocks:")
print(g.to_string())
Path(f"{a.out}_summary.json").write_text(json.dumps(dict(unedited=base, by_type=g.reset_index().to_dict("records"))))
print("MEANABL_OK", a.out)
