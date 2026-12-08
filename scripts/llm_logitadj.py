"""Is LASER on a language model just logit adjustment against frequent tokens?

Prediction from llm_vocab.py: LASER's gain comes from suppressing tokens the model favours after every
prompt (" the", ",", " a"). If so, a plain output-side fix with NO weight edit should recover much of it:

    adjusted log-prob(token) = log-prob(token) - tau * log prior(token)

prior(token) = the model's average next-token probability over the SELECT-half prompts (a "contextual
prior", cf. Zhao et al. 2021, calibrate-before-use). tau is chosen on select, reported on report.
Compared: unedited, unedited + adjustment, LASER, LASER + adjustment. Paired-bootstrap CIs on report.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.evaluate import paired_bootstrap
from laser.models import Target, pick_device

TAUS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--n", type=int, default=8000, help="must match the sweep's --n (same halves)")
ap.add_argument("--sweep", default=None)
ap.add_argument("--target", default=None)
ap.add_argument("--rho", type=float, default=None)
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
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else None)
    encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]; eos = tok.eos_token_id or 0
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
    facts = [(f"Fact {k} is about", f" thing{rng.integers(0, 9)}") for k in range(a.n)]
else:
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
    facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"]) for r in ds]
prompts = [encode(p) for p, _ in facts]
first = torch.tensor([encode(p + t)[len(encode(p))] if len(encode(p + t)) > len(encode(p)) else encode(t)[0]
                      for p, t in facts])
half = len(facts) // 2
sel, rep = torch.arange(half), torch.arange(half, len(facts))


@torch.no_grad()
def next_logprobs():
    """(n, vocab) next-token log-probabilities after each prompt, stored as float16 on CPU."""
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


def evaluate(lp, name):
    """Choose tau on select, report on report. Returns per-prompt correctness on report."""
    prior = torch.logsumexp(lp[sel].float(), 0) - np.log(len(sel))
    res = []
    for tau in TAUS:
        corr = []
        for idx in (sel, rep):
            adj = lp[idx].float() - tau * prior
            ok = (adj.argmax(1) == first[idx]).numpy()
            nll = float(-(F.log_softmax(adj, 1).gather(1, first[idx][:, None])).mean())
            corr.append((ok, nll))
        res.append((tau, corr))
        print(f"  {name:8s} tau {tau:<5} select acc {corr[0][0].mean()*100:6.2f} | report acc {corr[1][0].mean()*100:6.2f}, "
              f"first-token loss {corr[1][1]:.3f}", flush=True)
    best = max(res, key=lambda r: r[1][0][0].mean())
    return best[0], best[1][1][0], res[0][1][1][0]


lp0 = next_logprobs()
print("unedited model:")
tau0, ok_la, ok_base = evaluate(lp0, "unedited")
del lp0
with edited(target, a.rho, "top", 0):
    lp1 = next_logprobs()
print("LASER model:")
tau1, ok_both, ok_laser = evaluate(lp1, "LASER")

summary = {"unedited": ok_base.mean() * 100, f"unedited + adjustment (tau {tau0})": ok_la.mean() * 100,
           "LASER": ok_laser.mean() * 100, f"LASER + adjustment (tau {tau1})": ok_both.mean() * 100}
print("\nReport half, first-token recall (%), tau chosen on select:")
for k, v in summary.items():
    print(f"  {k:36s} {v:6.2f}")
print("\nPaired bootstrap on the report half (95% CI, points):")
for x, y, nx, ny in [(ok_la, ok_base, "adjustment", "unedited"), (ok_laser, ok_base, "LASER", "unedited"),
                     (ok_laser, ok_la, "LASER", "adjustment"), (ok_both, ok_laser, "LASER+adjustment", "LASER")]:
    d, lo, hi = paired_bootstrap(y.astype(bool), x.astype(bool))
    print(f"  {nx} - {ny}: {d*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]")
gain_l = summary["LASER"] - summary["unedited"]
gain_a = ok_la.mean() * 100 - summary["unedited"]
print(f"\nShare of LASER's gain recovered by logit adjustment alone: {gain_a / gain_l * 100:.0f}%" if gain_l else "")
json.dump({k: float(v) for k, v in summary.items()}, open(str(a.out) + "_summary.json", "w"), indent=1)
print("LOGITADJ_OK", a.out)
