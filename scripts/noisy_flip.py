"""Does rank reduction undo memorized label noise? (CIFAR-10N test suggested by the course staff)

LASER's explanation: the weak directions of a weight matrix store "noise", such as memorized wrong
answers, so removing them should help. On CIFAR-10N we know which training labels are wrong. After
fine-tuning on the noisy labels, we take the training images whose label is wrong and that the model
has MEMORIZED (it predicts the wrong label), and ask whether an edit flips them back to the true label.

Edits, all applied to the fine-tuned model from finetune_lt.py --dataset cifar10n:
  laser      one matrix of the fine-tuned weights cut to its top rho (blocks 6-11, mlp_in/mlp_out/attn_out)
  random     same matrix projected onto a random rho-subspace (3 seeds): the control for "laser"
  dw_top     every matrix = pretrained + top-r directions of the fine-tuning change dW
  dw_random  every matrix = pretrained + dW projected onto a random r-subspace (3 seeds)
  shrink     every matrix = pretrained + c * dW
  epoch      earlier checkpoints of the same run (model_epoch*.pt): early stopping as a reference

For each edit, on a fixed random subset of training images and on the clean test set:
  fix_mem    % of memorized noisy examples now predicted with their TRUE label (the denoising test)
  keep_mem   % of memorized noisy examples still predicted with their noisy label
  break      % of clean training examples, right before the edit, now wrong (the cost)
  test       clean test accuracy (select half used to pick the best edit of each family; report half reported)

  uv run python scripts/noisy_flip.py --dir ~/data/laser-vision/cifar10n_vitb16 --out results/noisy_flip
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from laser import cifar_lt, data, evaluate, models
from laser.edit import low_rank

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--data-root", default=None, help="CIFAR-10 folder used for fine-tuning")
ap.add_argument("--n-train", type=int, default=10000, help="training images scored (random, fixed seed)")
ap.add_argument("--blocks", default="6,7,8,9,10,11")
ap.add_argument("--mtypes", default="mlp_in,mlp_out,attn_out")
ap.add_argument("--rhos", default="0.1,0.01")
ap.add_argument("--ranks", default="4,16,64,256")
ap.add_argument("--scales", default="0.8,0.6,0.4,0.2")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.dir).expanduser()
dev = models.pick_device()
torch.manual_seed(0)

# ---- data: a fixed subset of training images (with both label sets) and the clean test set
lab = np.load(root / "train_labels.npz")
noisy_all, clean_all = lab["noisy"], lab["clean"]
if a.fake:
    xtr = cifar_lt.fake_cifar()[0]
else:
    xtr = cifar_lt.load_cifar10n(str(Path(a.data_root or "~/data/laser-vision/cifar10").expanduser()), str(lab["noise"]))[0]
idx = np.sort(np.random.default_rng(0).permutation(len(clean_all))[:a.n_train])
noisy, clean = noisy_all[idx], clean_all[idx]
test_imgs, test_y, meta = data.load_prepared(str(root / "test"), "all")
sp = json.loads((root / "test" / "splits.json").read_text())
sel, rep = np.array(sp["select"]), np.array(sp["report"])

final = models.load_checkpoint(str(root / "model.pt"), dev)
size = test_imgs.shape[-1]
x = torch.from_numpy(xtr[idx]).permute(0, 3, 1, 2).float()
train_imgs = torch.cat([F.interpolate(x[i:i + 1000], size=(size, size), mode="bilinear", align_corners=False)
                        for i in range(0, len(x), 1000)]).round().clamp(0, 255).byte().numpy()
p = final.preprocess
G_train = evaluate.GPUImages(train_imgs, p.mean, p.std, dev)
G_test = evaluate.GPUImages(test_imgs, p.mean, p.std, dev)
is_noisy = noisy != clean
print(f"{len(idx)} training images scored, {is_noisy.mean() * 100:.1f}% with a wrong label; "
      f"{len(test_y)} test images", flush=True)


def predict(model):
    return (evaluate.logits(model, G_train, a.batch).argmax(1).numpy(),
            evaluate.logits(model, G_test, a.batch).argmax(1).numpy())


# ---- the unedited fine-tuned model defines which examples are memorized / known
pt0, pe0 = predict(final.model)
memorized = is_noisy & (pt0 == noisy)
known = ~is_noisy & (pt0 == clean)
print(f"fine-tuned model: predicts the noisy label on {memorized.sum()} of {is_noisy.sum()} noisy examples "
      f"({memorized.sum() / max(1, is_noisy.sum()) * 100:.1f}% memorized); test acc {(pe0 == test_y).mean() * 100:.2f}",
      flush=True)

rows, preds = [], {}


def record(family, name, pt, pe, **extra):
    r = dict(family=family, config=name, **extra,
             fix_mem=(pt[memorized] == clean[memorized]).mean() * 100,
             keep_mem=(pt[memorized] == noisy[memorized]).mean() * 100,
             noisy_true=(pt[is_noisy] == clean[is_noisy]).mean() * 100,
             brk=(pt[known] != clean[known]).mean() * 100,
             train_clean_acc=(pt[~is_noisy] == clean[~is_noisy]).mean() * 100,
             test=(pe == test_y).mean() * 100, test_select=(pe[sel] == test_y[sel]).mean() * 100,
             test_report=(pe[rep] == test_y[rep]).mean() * 100)
    rows.append(r)
    preds[name] = pt
    print(f"{family:9s} {name:34s} fix_mem {r['fix_mem']:5.1f}  keep_mem {r['keep_mem']:5.1f}  "
          f"break {r['brk']:5.1f}  test {r['test']:5.2f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}.csv", index=False)


record("none", "fine-tuned", pt0, pe0)

# ---- pretrained weights (for dW) and the fine-tuned weights (to restore after every edit)
import timm
ck = torch.load(root / "model.pt", map_location="cpu", weights_only=False)
pre = timm.create_model(ck["timm_name"], pretrained=not a.fake, num_classes=ck["num_classes"])
W0 = {t.name: t.read(t.parameter().data).float().to(dev) for t in models._vit_targets(pre)}
del pre
T = {t.name: t for t in final.targets}
Wf = {n: t.read(t.parameter().data).float().clone() for n, t in T.items()}


def restore():
    for n, t in T.items():
        t.write(t.parameter().data, Wf[n])


# 1. LASER on single matrices of the fine-tuned model, and its random-subspace control
blocks = [int(b) for b in a.blocks.split(",") if int(b) < len(final.model.blocks)]
for t in [t for t in final.targets if t.layer in blocks and t.mtype in a.mtypes.split(",")]:
    for rho in [float(r) for r in a.rhos.split(",")]:
        t.write(t.parameter().data, low_rank(Wf[t.name], rho, "top"))
        record("laser", f"{t.name} rho {rho}", *predict(final.model), target=t.name, rho=rho)
        for s in range(a.seeds):
            t.write(t.parameter().data, low_rank(Wf[t.name], rho, "random", s))
            record("random", f"{t.name} rho {rho} seed {s}", *predict(final.model), target=t.name, rho=rho, seed=s)
        restore()

# 2. Keep only part of the fine-tuning change in every matrix
dW = {n: Wf[n] - W0[n] for n in T}
svd = {n: torch.linalg.svd(d, full_matrices=False) for n, d in dW.items()}
for r in [int(x) for x in a.ranks.split(",")]:
    for n, t in T.items():
        U, S, Vh = svd[n]
        t.write(t.parameter().data, W0[n] + (U[:, :r] * S[:r]) @ Vh[:r])
    record("dw_top", f"pretrained + top-{r} of dW", *predict(final.model), rank=r)
    for s in range(a.seeds):
        g = torch.Generator().manual_seed(s)
        for n, t in T.items():
            Q, _ = torch.linalg.qr(torch.randn(dW[n].shape[1], r, generator=g).to(dev))
            t.write(t.parameter().data, W0[n] + dW[n] @ Q @ Q.T)
        record("dw_random", f"pretrained + random-{r} of dW seed {s}", *predict(final.model), rank=r, seed=s)
    restore()
for c in [float(x) for x in a.scales.split(",")]:
    for n, t in T.items():
        t.write(t.parameter().data, W0[n] + c * dW[n])
    record("shrink", f"pretrained + {c} x dW", *predict(final.model), scale=c)
restore()
del svd

# 3. Earlier checkpoints of the same run (early stopping as a reference point)
for ckp in sorted(root.glob("model_epoch*.pt"), key=lambda q: int(re.findall(r"\d+", q.stem)[-1])):
    b = models.load_checkpoint(str(ckp), dev)
    record("epoch", ckp.stem.replace("model_", ""), *predict(b.model))
    del b

# ---- summary
df = pd.DataFrame(rows)
df.to_csv(f"{a.out}.csv", index=False)
pd.set_option("display.width", 200)
cols = ["fix_mem", "keep_mem", "noisy_true", "brk", "test_report"]


def ci(name, ref=None):
    """95% bootstrap CI of fix_mem for one config (examples resampled)."""
    hit = (preds[name][memorized] == clean[memorized]).astype(float)
    rng = np.random.default_rng(0)
    bs = [hit[rng.integers(0, len(hit), len(hit))].mean() * 100 for _ in range(2000)]
    return f"[{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]"


print(f"\nMemorized noisy examples: {memorized.sum()} (of {is_noisy.sum()} noisy training examples in the subset).")
print("fix_mem = % of them predicted with the TRUE label after the edit; keep_mem = still the noisy label;")
print("break = % of correctly-predicted clean training examples now wrong; test_report = clean test accuracy (report half).\n")
best = []
for fam, key in (("laser", "test_select"), ("laser", "fix_mem"), ("dw_top", "test_select"),
                 ("shrink", "test_select"), ("epoch", "test_select")):
    d = df[df.family == fam]
    if len(d):
        r = d.loc[d[key].idxmax()]
        best.append(dict(choice=f"best {fam} by {'test (select)' if key == 'test_select' else 'fix_mem'}", **r))
summary = pd.DataFrame([dict(choice="fine-tuned as is", **df.iloc[0])] + best)
summary["fix_mem 95% CI"] = [ci(c) for c in summary.config]
print(summary[["choice", "config"] + cols + ["fix_mem 95% CI"]].round(2).to_string(index=False))

# LASER vs its own random control, matrix by matrix
lz = df[df.family == "laser"].set_index(["target", "rho"])
rd = df[df.family == "random"].groupby(["target", "rho"])[["fix_mem", "brk", "test"]].mean()
cmp = lz[["fix_mem", "brk", "test"]].merge(rd.add_suffix("_random"), left_index=True, right_index=True).reset_index()
cmp["fix_minus_random"] = cmp.fix_mem - cmp.fix_mem_random
print("\nLASER vs random subspace of the same size (mean of seeds), sorted by fix_mem:")
print(cmp.sort_values("fix_mem", ascending=False).round(2).head(12).to_string(index=False))
print(f"\nLASER beats its random control on fix_mem for {(cmp.fix_minus_random > 0).sum()} of {len(cmp)} edits "
      f"(mean difference {cmp.fix_minus_random.mean():+.2f} points).")
dw = df[df.family.isin(["dw_top", "dw_random"])].groupby(["family", "rank"])[cols].mean().round(2)
print("\nKeeping part of dW (random = mean of seeds):")
print(dw.to_string())
print("\nShrinking dW and earlier checkpoints:")
print(df[df.family.isin(["shrink", "epoch"])][["config"] + cols].round(2).to_string(index=False))
Path(f"{a.out}_summary.json").write_text(json.dumps(dict(
    memorized=int(memorized.sum()), noisy=int(is_noisy.sum()), n_train=len(idx),
    summary=summary.drop(columns=["fix_mem 95% CI"]).to_dict("records")), default=float))
print("NOISY_OK", a.out)
