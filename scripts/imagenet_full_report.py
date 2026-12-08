"""Summarise the full-split ImageNet sweep (slurm/imagenet_full.sbatch): choose on select, report on report."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from laser import data, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--data", required=True, help="prepared ImageNet dir (for report labels)")
a = ap.parse_args()
R = Path(a.dir).expanduser()


def load(split):
    fs = [R / f"sweep_{split}.jsonl"] + sorted(R.glob(f"random_s*_{split}.jsonl"))
    df = pd.concat([pd.read_json(f, lines=True) for f in fs if f.exists()], ignore_index=True)
    return df.drop_duplicates("key")


sel, rep = load("select"), load("report")
b_sel = sel[sel["mode"] == "none"].iloc[0]
b_rep = rep[rep["mode"] == "none"].iloc[0]
cols = ["target", "layer", "mtype", "rho", "mode", "seed"]
m = sel[sel["mode"] != "none"].merge(rep[rep["mode"] != "none"], on=cols, suffixes=("_sel", "_rep"))
for s in ("sel", "rep"):
    base = b_sel if s == "sel" else b_rep
    m[f"dacc_{s}"] = (m[f"acc_{s}"] - base["acc"]) * 100
    m[f"dloss_{s}"] = m[f"loss_{s}"] - base["loss"]
pd.set_option("display.width", 200)
print(f"Unedited ViT-B/16: select acc {b_sel['acc'] * 100:.2f} (n={b_sel['n']}), report acc {b_rep['acc'] * 100:.2f} "
      f"(n={b_rep['n']}); loss {b_sel['loss']:.4f} / {b_rep['loss']:.4f}\n")

print("1. Single-matrix edits that raise accuracy (points), per edit type:")
for mode, g in m.groupby("mode"):
    g = g if mode != "random" else g.groupby(["target", "rho"], as_index=False)[["dacc_sel", "dacc_rep"]].mean()
    both = ((g.dacc_sel > 0) & (g.dacc_rep > 0)).sum()
    print(f"  {mode:7s} {len(g):4d} edits | better on select: {(g.dacc_sel > 0).sum():3d} | better on report: "
          f"{(g.dacc_rep > 0).sum():3d} | better on both: {both:3d} | best select {g.dacc_sel.max():+.2f} | "
          f"mean report {g.dacc_rep.mean():+.2f}")

_, y_rep, _ = data.load_prepared(str(Path(a.data).expanduser()), "report")
pred_dir = R / "preds"
base_correct = np.load(pred_dir / f"{b_rep['key']}.npy") == y_rep
print("\n   Best edit of each type chosen on SELECT, scored on REPORT (paired bootstrap 95% CI):")
for mode in ("top", "shrink"):
    g = m[m["mode"] == mode]
    r = g.loc[g.dacc_sel.idxmax()]
    c = np.load(pred_dir / f"{r['key_rep']}.npy") == y_rep
    diff = c.astype(np.float32) - base_correct.astype(np.float32); rng = np.random.default_rng(0)
    bs = np.concatenate([diff[rng.integers(0, len(diff), (100, len(diff)))].mean(1) for _ in range(20)])
    d, lo, hi = diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    print(f"   {mode:7s} {r['target']} rho {r['rho']}: select {r.dacc_sel:+.2f}, report {d * 100:+.2f} "
          f"[{lo * 100:+.2f}, {hi * 100:+.2f}]; loss change on report {r.dloss_rep:+.4f}")

print("\n2. LASER (top) vs random subspace of the same size (mean of 5 seeds), report half:")
top = m[m["mode"] == "top"].set_index(["target", "rho"])
rnd = m[m["mode"] == "random"].groupby(["target", "rho"])
cmp = top[["dacc_rep", "dloss_rep"]].join(rnd[["dacc_rep", "dloss_rep"]].mean(), rsuffix="_random", how="inner")
cmp = cmp.join(rnd["dacc_rep"].std().rename("random_sd"))
cmp["top_minus_random"] = cmp.dacc_rep - cmp.dacc_rep_random
for rho, g in cmp.groupby(level="rho"):
    print(f"  rho {rho}: LASER better than random on {(g.top_minus_random > 0).sum()} of {len(g)} matrices; "
          f"mean accuracy change LASER {g.dacc_rep.mean():+.2f} vs random {g.dacc_rep_random.mean():+.2f} "
          f"(seed sd {g.random_sd.mean():.2f})")
by_type = cmp.reset_index().merge(m[["target", "mtype"]].drop_duplicates(), on="target") \
    .groupby(["mtype", "rho"])[["dacc_rep", "dacc_rep_random"]].mean().round(2)
print("\n   By matrix type (mean accuracy change, report half):")
print(by_type.to_string())
print("\n   Ten edits with the largest report-half gain:")
print(m.sort_values("dacc_rep", ascending=False)[["target", "rho", "mode", "seed", "dacc_sel", "dacc_rep", "dloss_rep"]]
      .head(10).round(3).to_string(index=False))
m.to_csv(R / "summary.csv", index=False)
print("INREPORT_OK", R / "summary.csv")
