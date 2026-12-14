"""Can a smarter weight-free 'habit' correction match LASER on CounterFact? Same 8,000 facts and halves as
llm_examples.py; tau chosen on select. global / template (mean over same-template select prompts) / cf (subject
replaced by "N/A") priors, each also applied only among the unedited top-10 tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/gpt-j-6b")
ap.add_argument("--target", default="layers.27.mlp_in")
ap.add_argument("--rho", type=float, default=0.01)
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--min-group", type=int, default=5)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = pick_device()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
log = open(f"{a.out}.txt", "w")


def say(s=""):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


if a.fake:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=200, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                                             intermediate_size=256)).eval()

    class Tok:
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [sum(map(ord, w)) % 190 + 1 for w in s.split()] or [0]}
    tok, eos = Tok(), 0
    rng = np.random.default_rng(0)
    T = ["{} is a citizen of", "{} speaks", "The capital of {} is", "{} works in"]
    facts = [(T[i % 4].format(f"s{i}"), f" o{rng.integers(20)}", f"s{i}") for i in range(400)]
else:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev != "cpu" else None).eval()
    eos = tok.eos_token_id or 0
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
    facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"], r["subject"])
             for r in ds]
model = model.to(dev)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
base = model.gpt_neox if hasattr(model, "gpt_neox") else model.transformer
head = model.get_output_embeddings()
i, kind = int(a.target.split(".")[1]), a.target.split(".")[2]
m = layers[i].mlp
mod = {"mlp_in": getattr(m, "dense_h_to_4h", None) or getattr(m, "fc_in", None),
       "mlp_out": getattr(m, "dense_4h_to_h", None) or getattr(m, "fc_out", None)}[kind]
target = Target(a.target, i, kind, mod)

prompts = [enc(p) for p, _, _ in facts]
first = torch.tensor([enc(p + t)[len(enc(p))] if len(enc(p + t)) > len(enc(p)) else enc(t)[0] for p, t, _ in facts])
templates = [p.replace(s, "{}", 1) if s in p else p for p, _, s in facts]
tnames = sorted(set(templates))
tid = np.array([tnames.index(t) for t in templates])
cf_prompts = [enc(t.replace("{}", "N/A")) for t in tnames]
N = len(facts)
half = N // 2
sel, rep = np.arange(half), np.arange(half, N)
say(f"{a.model}: {N} facts, {len(tnames)} templates; LASER {a.target} rho {a.rho}")


@torch.no_grad()
def logprobs(ps):
    out = [None] * len(ps)
    order = sorted(range(len(ps)), key=lambda k: len(ps[k]))
    for s in range(0, len(order), a.batch):
        bi = order[s:s + a.batch]
        Lm = max(len(ps[k]) for k in bi)
        ids = torch.full((len(bi), Lm), eos, dtype=torch.long)
        att = torch.zeros_like(ids)
        for r, k in enumerate(bi):
            ids[r, :len(ps[k])] = torch.tensor(ps[k]); att[r, :len(ps[k])] = 1
        h = base(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        last = h[torch.arange(len(bi)), att.sum(1).to(dev) - 1]
        lp = F.log_softmax(head(last).float(), -1).half().cpu()
        for r, k in enumerate(bi):
            out[k] = lp[r]
    return torch.stack(out)


lp0, cf0 = logprobs(prompts), logprobs(cf_prompts)
with edited(target, a.rho, "top", 0):
    lp1 = logprobs(prompts)
V = lp0.shape[1]


def logmean(x):
    return torch.logsumexp(x.float(), 0) - np.log(len(x))


g_prior = logmean(lp0[sel])
t_prior = torch.stack([logmean(lp0[sel[tid[sel] == j]]) if (tid[sel] == j).sum() >= a.min_group else g_prior
                       for j in range(len(tnames))])
cf_prior = cf0.float()
top10 = lp0.float().topk(10, 1).indices
PRIORS = {"global": lambda idx: g_prior.expand(len(idx), V),
          "template": lambda idx: t_prior[tid[idx]],
          "cf": lambda idx: cf_prior[tid[idx]]}
TAUS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def correct(kind, tau, restrict, idx, chunk=500):
    out = []
    for s in range(0, len(idx), chunk):
        ix = idx[s:s + chunk]
        sc = lp0[ix].float() - tau * PRIORS[kind](ix)
        if restrict:
            keep = torch.full_like(sc, float("-inf"))
            keep.scatter_(1, top10[ix], sc.gather(1, top10[ix]))
            sc = keep
        out.append(sc.argmax(1) == first[ix])
    return torch.cat(out).numpy()


ok = {"unedited": (lp0.float().argmax(1) == first).numpy(), "LASER": (lp1.float().argmax(1) == first).numpy()}
for kind in PRIORS:
    for restrict in (False, True):
        name = ("top10-" if restrict else "") + kind
        accs = {t: correct(kind, t, restrict, sel).mean() for t in TAUS}
        t = max(TAUS, key=lambda t: (accs[t], -t))
        ok[f"{name} (tau {t})"] = correct(kind, t, restrict, np.arange(N))


def boot(x, y, n=2000):
    d = y.astype(float) - x.astype(float)
    r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() * 100 for _ in range(n)]
    return d.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


gain = ok["LASER"][rep].mean() - ok["unedited"][rep].mean()
fixL = ~ok["unedited"] & ok["LASER"]
say(f"\nReport half ({len(rep)} facts), recall %; CIs are method - LASER")
rows = []
for k, v in ok.items():
    m_, lo, hi = boot(ok["LASER"][rep], v[rep])
    fx = ~ok["unedited"] & v
    share = (v[rep].mean() - ok["unedited"][rep].mean()) / gain * 100 if gain > 0 else float("nan")
    both = (fx & fixL)[rep].sum()
    rows.append(dict(method=k, recall=v[rep].mean() * 100, minus_laser=m_, lo=lo, hi=hi, share=share,
                     fixes=int(fx[rep].sum()), shared_with_laser=int(both), broken=int((ok["unedited"] & ~v)[rep].sum())))
    say(f"  {k:28s} {v[rep].mean() * 100:6.2f}   vs LASER {m_:+6.2f} [{lo:+.2f}, {hi:+.2f}]   share of gain {share:5.0f}%"
        f"   fixes {fx[rep].sum():4d} (with LASER {both:4d})   breaks {(ok['unedited'] & ~v)[rep].sum():4d}")
Path(f"{a.out}.json").write_text(json.dumps(dict(model=a.model, target=a.target, rho=a.rho, rows=rows), default=float))
say("HABIT_OK " + a.out)
