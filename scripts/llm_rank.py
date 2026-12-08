"""Which facts does LASER fix: rare ones (the paper's claim) or ones the model already ranked 2nd?

For every CounterFact prompt (same n, shuffle and halves as llm_laser.py), records before and after the
best LASER edit: whether the true answer's first token is top-1, the answer's RANK before the edit, and
whether the unedited top-1 was a function word. Joins the Pile co-occurrence count saved by llm_rare.py
(results/pile_counts.json; missing counts are left out).

Report half only (the edit was chosen on the select half):
  A. gain by Pile frequency, in the paper's bins (<50, 50-1000, >1000 co-occurrences)
  B. gain by the answer's rank before the edit (1, 2, 3-10, 11-100, >100)
  C. both at once: does frequency still matter once rank is known?
Absolute gain (points) and relative gain (after / before), with paired-bootstrap 95% CIs.
Writes <out>_perprompt.csv, <out>_tables.txt and a two-panel figure <out>.png for slides.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from laser.edit import edited
from laser.evaluate import paired_bootstrap
from laser.models import Target, pick_device

FUNCTION_WORDS = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "for", "by", "with", "from", "as",
                  "is", "was", "be", "it", "its", "his", "her", "their", "this", "that", "which", "who", "not",
                  ",", ".", ":", ";", "-", "'", '"', "(", ")", "\n", "also", "one", "first", "both", "two"}
FREQ_BINS = [(-1, 49, "<50"), (50, 1000, "50–1,000"), (1001, float("inf"), ">1,000")]
RANK_BINS = [(1, 1, "1st"), (2, 2, "2nd"), (3, 10, "3rd–10th"), (11, 100, "11th–100th"), (101, 10 ** 9, ">100th")]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--sweep", default=None)
ap.add_argument("--target", default=None)
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--cache", default="results/pile_counts.json")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = pick_device()

if a.sweep:
    rows = [json.loads(l) for l in open(a.sweep) if l.strip()]
    best = max((r for r in rows if r["mode"] == "top"), key=lambda r: r["select_acc"])
    a.target, a.rho = best["target"], best["rho"]
print(f"LASER edit: {a.target} rho {a.rho}", flush=True)

if a.fake:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=256, hidden_size=64, num_hidden_layers=4,
                                             num_attention_heads=4, intermediate_size=256))
    encode = lambda s: list(s.encode("utf-8")); eos = 0
    decode = lambda i: chr(i) if 32 <= i < 127 else f"<{i}>"
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else None)
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]; eos = tok.eos_token_id or 0
    decode = lambda i: tok.decode([i])
model = model.eval().to(dev)
if dev != "cpu":
    model = model.half()
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
i = int(a.target.split(".")[1]); kind = a.target.split(".")[2]
L = layers[i]
mod = {"mlp_in": getattr(L.mlp, "dense_h_to_4h", None) or getattr(L.mlp, "fc_in", None),
       "mlp_out": getattr(L.mlp, "dense_4h_to_h", None) or getattr(L.mlp, "fc_out", None)}[kind]
target = Target(a.target, i, kind, mod)

if a.fake:
    rng = np.random.default_rng(0)
    facts = [(f"Fact {k} is about", f" thing{rng.integers(0, 9)}", f"S{k}") for k in range(a.n)]
else:
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
    facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"],
              r["subject"]) for r in ds]
prompts = [encode(p) for p, _, _ in facts]
first = torch.tensor([encode(p + t)[len(encode(p))] if len(encode(p + t)) > len(encode(p)) else encode(t)[0]
                      for p, t, _ in facts])
half = len(facts) // 2
V = model.get_output_embeddings().weight.shape[0]
is_fn = torch.tensor([decode(v).strip().lower() in FUNCTION_WORDS or decode(v).strip() == "" for v in range(V)])


@torch.no_grad()
def scan():
    """Per prompt: rank of the answer's first token (1 = top), and the top-1 token."""
    rank, top = torch.zeros(len(prompts), dtype=torch.long), torch.zeros(len(prompts), dtype=torch.long)
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    for s in range(0, len(order), a.batch):
        bi = order[s:s + a.batch]
        Lm = max(len(prompts[k]) for k in bi)
        ids = torch.full((len(bi), Lm), eos, dtype=torch.long); att = torch.zeros_like(ids)
        for r, k in enumerate(bi):
            ids[r, :len(prompts[k])] = torch.tensor(prompts[k]); att[r, :len(prompts[k])] = 1
        lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
        last = torch.stack([lg[r, len(prompts[k]) - 1] for r, k in enumerate(bi)]).cpu()
        ans = first[bi]
        rank[bi] = (last > last.gather(1, ans[:, None])).sum(1) + 1
        top[bi] = last.argmax(1)
    return rank, top


rank0, top0 = scan()
with edited(target, a.rho, "top", 0):
    rank1, top1 = scan()

cache_p = Path(a.cache)
cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
if a.fake and not cache:
    cache = {f"{s} AND {t.strip()}": int(abs(hash(s)) % 3000) for _, t, s in facts}
counts = np.array([cache.get(f"{s.strip()} AND {t.strip()}", np.nan) for _, t, s in facts], dtype=float)

df = pd.DataFrame(dict(subject=[f[2] for f in facts], object=[f[1] for f in facts],
                       split=["select"] * half + ["report"] * (len(facts) - half), count=counts,
                       rank_before=rank0.numpy(), rank_after=rank1.numpy(),
                       acc0=(rank0 == 1).numpy().astype(int), acc1=(rank1 == 1).numpy().astype(int),
                       top_before_function_word=is_fn[top0].numpy()))
df.to_csv(str(a.out) + "_perprompt.csv", index=False)
rep = df[df.split == "report"].copy()
print(f"report half: {len(rep)} facts, {rep['count'].notna().sum()} with Pile counts", flush=True)


def label(x, bins):
    for lo, hi, name in bins:
        if lo <= x <= hi:
            return name
    return None


rep["freq_bin"] = [label(c, FREQ_BINS) if c == c else None for c in rep["count"]]
rep["rank_bin"] = [label(r, RANK_BINS) for r in rep["rank_before"]]


def table(g, by, order):
    out = []
    for name in order:
        s = g[g[by] == name]
        if len(s) == 0:
            continue
        d, lo, hi = paired_bootstrap(s.acc0.values.astype(bool), s.acc1.values.astype(bool))
        b, af = s.acc0.mean() * 100, s.acc1.mean() * 100
        out.append(dict(group=name, n=len(s), before=b, after=af, gain=d * 100, ci_lo=lo * 100, ci_hi=hi * 100,
                        ratio=(af / b) if b > 0 else np.nan,
                        fixed_share=(s.acc1[s.acc0 == 0].mean() * 100) if (s.acc0 == 0).any() else np.nan))
    return pd.DataFrame(out)


A = table(rep[rep.freq_bin.notna()], "freq_bin", [n for *_, n in FREQ_BINS])
B = table(rep, "rank_bin", [n for *_, n in RANK_BINS])
C = rep[rep.freq_bin.notna()].pivot_table(index="rank_bin", columns="freq_bin", values="acc1", aggfunc="mean")
C0 = rep[rep.freq_bin.notna()].pivot_table(index="rank_bin", columns="freq_bin", values="acc0", aggfunc="mean")
Cn = rep[rep.freq_bin.notna()].pivot_table(index="rank_bin", columns="freq_bin", values="acc1", aggfunc="size")
order_r = [n for *_, n in RANK_BINS if n in C.index]
order_f = [n for *_, n in FREQ_BINS if n in C.columns]
Cg = ((C - C0) * 100).reindex(index=order_r, columns=order_f).round(1)
Cn = Cn.reindex(index=order_r, columns=order_f)
fw = rep[rep.rank_before == 2]
fw_share = fw.top_before_function_word.mean() * 100 if len(fw) else float("nan")
sp = pd.Series(np.log1p(rep["count"].values)).rank().corr(pd.Series((rep.acc1 - rep.acc0).values).rank())

pd.set_option("display.width", 170)
lines = [f"Edit {a.target} rho {a.rho}. Report half, first-token recall (%). fixed_share = % of facts wrong before that are right after.",
         "\nA. By Pile co-occurrence (the paper's bins):", A.round(2).to_string(index=False),
         "\nB. By the answer's rank before the edit:", B.round(2).to_string(index=False),
         "\nC. Gain (points) by rank (rows) x frequency (columns):", Cg.to_string(),
         "\n   number of facts per cell:", Cn.to_string(),
         f"\nFacts whose answer was 2nd before the edit: top-1 was a function word for {fw_share:.1f}% of them.",
         f"Spearman(log count, per-fact change) on facts with counts: {sp:+.3f}"]
text = "\n".join(lines)
print(text)
Path(str(a.out) + "_tables.txt").write_text(text)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for k, (T, title, xl) in enumerate([(A, "By how often the fact appears in the Pile", "subject–object co-occurrences in the Pile"),
                                    (B, "By where the answer ranked before the edit", "rank of the true answer before the edit")]):
    T = T.assign(gain=T.gain.fillna(0), ci_lo=T.ci_lo.fillna(T.gain.fillna(0)), ci_hi=T.ci_hi.fillna(T.gain.fillna(0)))
    x = np.arange(len(T))
    ax[k].bar(x, T.gain, color="#0072B2" if k else "#9aa5b1", width=0.6)
    ax[k].errorbar(x, T.gain, yerr=[T.gain - T.ci_lo, T.ci_hi - T.gain], fmt="none", ecolor="#333", capsize=3)
    for xi, r in zip(x, T.itertuples()):
        ax[k].text(xi, max(r.ci_hi, 0) + 1.5, f"{r.before:.0f}→{r.after:.0f}%\nn={r.n}", ha="center", fontsize=8)
    ax[k].set_xticks(x); ax[k].set_xticklabels(T.group); ax[k].set_xlabel(xl); ax[k].set_title(title)
    ax[k].axhline(0, color="#888", lw=1)
    ax[k].spines[["top", "right"]].set_visible(False)
ys = pd.concat([A[["ci_lo", "ci_hi"]], B[["ci_lo", "ci_hi"]]]).fillna(0).values
ax[0].set_ylim(min(0.0, ys.min()) - 2, max(5.0, ys.max()) + 8)
ax[0].set_ylabel("LASER gain in fact recall (points, 95% CI)")
fig.suptitle(f"{a.model}: which facts does LASER fix? (held-out half)", fontsize=10, y=1.02)
fig.tight_layout()
fig.savefig(str(a.out) + ".png", dpi=170, bbox_inches="tight")
print("RANK_OK", a.out)
