"""Show, fact by fact, what LASER does to a language model's answer: reordering, not denoising.

For the held-out (report) half of CounterFact, compares three models on every fact:
  unedited | unedited + prior subtraction (no weight change) | LASER
and prints
  1. OVERLAP: of the facts LASER fixes, how many the weight-free prior subtraction also fixes (same mechanism?)
  2. WHERE FIXED FACTS CAME FROM: rank of the true answer before the edit, for rare (<50 Pile co-occurrences)
     and common (>1,000) facts. If LASER recovered lost rare knowledge, rare fixes would come from deep ranks.
  3. EXAMPLES with their top-5 next tokens and probabilities before and after:
       a rare fact LASER fixes (true answer was 2nd behind a function word),
       a rare fact LASER cannot fix (true answer ranked beyond 100: no knowledge to reorder),
       a fact LASER breaks.

  python scripts/llm_examples.py --model EleutherAI/gpt-j-6b --sweep results/llm_gptj.jsonl --out results/examples_gptj
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

FUNC = {"the", "a", "an", "of", "in", "to", "and", "or", "is", "was", "on", "at", "for", "by", "with", "as", "from",
        "that", "this", "it", "his", "her", "their", "its", "be", "not", "also", "one", "two", "",
        ",", ".", ":", ";", "-", "(", ")", '"', "'", "...", "\n", "–", "—"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/gpt-j-6b")
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--sweep", default=None)
ap.add_argument("--target", default=None)
ap.add_argument("--rho", type=float, default=None)
ap.add_argument("--tau", type=float, default=0.4, help="prior-subtraction strength (0.4 was chosen on select for every model)")
ap.add_argument("--cache", default="results/pile_counts.json")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--per-kind", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = pick_device()

if a.sweep:
    rows = [json.loads(l) for l in open(a.sweep) if l.strip()]
    best = max((r for r in rows if r["mode"] == "top"), key=lambda r: r["select_acc"])
    a.target, a.rho = best["target"], best["rho"]
print(f"LASER edit: {a.target} rho {a.rho}; prior subtraction tau {a.tau}", flush=True)

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else None)
model = model.eval().to(dev)
if dev != "cpu":
    model = model.half()
encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
eos = tok.eos_token_id or 0
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
i = int(a.target.split(".")[1]); kind = a.target.split(".")[2]
Lr = layers[i]
mod = {"mlp_in": getattr(Lr.mlp, "dense_h_to_4h", None) or getattr(Lr.mlp, "fc_in", None),
       "mlp_out": getattr(Lr.mlp, "dense_4h_to_h", None) or getattr(Lr.mlp, "fc_out", None)}[kind]
target = Target(a.target, i, kind, mod)

ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"], r["subject"])
         for r in ds]
prompts = [encode(p) for p, _, _ in facts]
first = torch.tensor([encode(p + t)[len(encode(p))] if len(encode(p + t)) > len(encode(p)) else encode(t)[0]
                      for p, t, _ in facts])
half = len(facts) // 2
sel, rep = torch.arange(half), torch.arange(half, len(facts))
cp = Path(a.cache)
cache = json.loads(cp.read_text()) if cp.exists() else {}
counts = np.array([cache.get(f"{s.strip()} AND {t.strip()}", np.nan) for _, t, s in facts], dtype=float)


@torch.no_grad()
def next_logprobs():
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    for s in range(0, len(order), a.batch):
        bi = order[s:s + a.batch]
        Lm = max(len(prompts[k]) for k in bi)
        ids = torch.full((len(bi), Lm), eos, dtype=torch.long); att = torch.zeros_like(ids)
        for r, k in enumerate(bi):
            ids[r, :len(prompts[k])] = torch.tensor(prompts[k]); att[r, :len(prompts[k])] = 1
        lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
        for r, k in enumerate(bi):
            out[k] = F.log_softmax(lg[r, len(prompts[k]) - 1], -1).half().cpu()
    return torch.stack(out)


def rank_of_true(lp):
    t = lp.float().gather(1, first[:, None])
    return (lp.float() > t).sum(1).numpy() + 1


lp0 = next_logprobs()
with edited(target, a.rho, "top", 0):
    lp1 = next_logprobs()
prior = torch.logsumexp(lp0[sel].float(), 0) - np.log(len(sel))
lpA = lp0.float() - a.tau * prior                       # weight-free prior subtraction (scores, not renormalised)
r0, r1, rA = rank_of_true(lp0), rank_of_true(lp1), rank_of_true(lpA)
R = rep.numpy()
ok0, ok1, okA = r0[R] == 1, r1[R] == 1, rA[R] == 1
fixL, fixA = ~ok0 & ok1, ~ok0 & okA
lines = []
say = lambda s="": (lines.append(s), print(s, flush=True))

say(f"\nReport half: {len(R)} facts. Recall: unedited {ok0.mean()*100:.1f}%, prior subtraction {okA.mean()*100:.1f}%, "
    f"LASER {ok1.mean()*100:.1f}%")
say("\n1. Same mechanism? Facts fixed (wrong before, right after):")
say(f"   LASER fixes {fixL.sum()}; prior subtraction fixes {fixA.sum()}; both fix {(fixL & fixA).sum()}")
say(f"   {(fixL & fixA).sum() / max(1, fixA.sum()) * 100:.0f}% of the facts prior subtraction fixes are also fixed by LASER;"
    f" {(fixL & fixA).sum() / max(1, fixL.sum()) * 100:.0f}% of LASER's fixes are reproduced without touching a weight.")

c = counts[R]
bins = {"rare (<50)": c < 50, "medium (50-1,000)": (c >= 50) & (c <= 1000), "common (>1,000)": c > 1000}
say("\n2. Where LASER's fixes come from: rank of the true answer BEFORE the edit, among facts LASER fixes")
say(f"   {'facts':18s} {'fixed':>6s} {'was 2nd':>8s} {'2nd-10th':>9s} {'beyond 10th':>12s}")
for name, m in bins.items():
    f = fixL & m
    if f.sum():
        rb = r0[R][f]
        say(f"   {name:18s} {f.sum():6d} {np.mean(rb == 2)*100:7.0f}% {np.mean(rb <= 10)*100:8.0f}% {np.mean(rb > 10)*100:11.0f}%")
for name, m in bins.items():
    deep = m & (r0[R] > 100)
    if deep.sum():
        say(f"   {name}: of {deep.sum()} facts whose answer was ranked beyond 100, LASER fixes {(fixL & deep).sum()}")


def top5(lp, k):
    v, ix = lp[k].float().softmax(-1).topk(5)
    return ", ".join(f"{tok.decode([int(j)])!r} {float(p)*100:.1f}%" for p, j in zip(v, ix))


def show(title, ks):
    say(f"\n{title}")
    for k in ks[:a.per_kind]:
        p, t, s = facts[k]
        say(f"  · \"{p}\" → true answer {t!r} (Pile co-occurrences: {'?' if counts[k] != counts[k] else int(counts[k])})")
        say(f"    unedited      rank {r0[k]:>5}: {top5(lp0, k)}")
        say(f"    prior-subtr.  rank {rA[k]:>5}: {top5(lpA, k)}")
        say(f"    LASER         rank {r1[k]:>5}: {top5(lp1, k)}")


top1_0 = lp0.float().argmax(1).numpy()
is_func = np.array([tok.decode([int(j)]).strip().lower() in FUNC for j in top1_0])
rng = np.random.default_rng(0)
pick = lambda m: list(rng.permutation(R[m]))
show("3a. Rare facts LASER fixes, where the answer was 2nd behind a function word (reordering):",
     pick(fixL & bins["rare (<50)"] & (r0[R] == 2) & is_func[R]))
show("3b. Rare facts LASER cannot fix: the answer was ranked beyond 100 (nothing to reorder):",
     pick(~ok1 & bins["rare (<50)"] & (r0[R] > 100)))
show("3c. Facts LASER breaks (right before, wrong after):", pick(ok0 & ~ok1))
Path(f"{a.out}.txt").write_text("\n".join(lines) + "\n")
print("EXAMPLES_OK", a.out)
