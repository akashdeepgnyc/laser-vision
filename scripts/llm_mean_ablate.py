"""Language version of the vision mean-ablation test: is the strongest direction of the matrix LASER edits a constant?

For one MLP matrix W with SVD W = sum_i s_i u_i v_i^T, the top-k part's output at every token is
sum_{i<=k} s_i u_i (v_i . x). We change only the numbers c_i = v_i . x:
  zero   c_i -> 0                              (delete the strongest k directions)
  mean   c_i -> average of c_i over all tokens of the select-half prompts (mean-ablation)
const_share = ||W_k mu||^2 / E||W_k x||^2 (1 = the same output vector for every token).
Scored by CounterFact first-token recall on the report half (same 8,000 facts and halves as llm_habit.py).

  python scripts/llm_mean_ablate.py --model EleutherAI/pythia-1.4b --targets layers.23.mlp_in --rho 0.1 --out results/meanab_pythia14b
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--targets", default="layers.23.mlp_in")
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--ks", default="1,3,7")
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = pick_device()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
log = open(f"{a.out}.txt", "w")


def say(s=""):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev != "cpu" else None).eval()
eos = tok.eos_token_id or 0
ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"]) for r in ds]
model = model.to(dev)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
base = model.gpt_neox if hasattr(model, "gpt_neox") else model.transformer
head = model.get_output_embeddings()


def module_of(name):
    i, kind = int(name.split(".")[1]), name.split(".")[2]
    m = layers[i].mlp
    return {"mlp_in": getattr(m, "dense_h_to_4h", None) or getattr(m, "fc_in", None),
            "mlp_out": getattr(m, "dense_4h_to_h", None) or getattr(m, "fc_out", None)}[kind], i, kind


prompts = [enc(p) for p, _ in facts]
first = torch.tensor([enc(p + t)[len(enc(p))] if len(enc(p + t)) > len(enc(p)) else enc(t)[0] for p, t in facts])
N = len(facts)
half = N // 2
sel, rep = np.arange(half), np.arange(half, N)
ks = [int(k) for k in a.ks.split(",")]
K = max(ks)
say(f"{a.model}: {N} facts (select {half}, report {N - half}); targets {a.targets}; k {ks}")
MASK, STATE = {}, {}


def hook(mod, inp, out):
    st = STATE.get(mod)
    if st is None:
        return None
    x = inp[0].float()
    c = x @ st["Vh"].T
    if st["mode"] == "stats":
        m = MASK["m"].unsqueeze(-1).float()
        st["sum_c"] += (c * m).sum((0, 1))
        st["sum_sq"] += (((c * st["S"]) ** 2) * m).sum((0, 1))
        st["count"] += m.sum()
        return None
    k = st["k"]
    new = st["cbar"][:k].expand_as(c[..., :k]) if st["mode"] == "mean" else torch.zeros_like(c[..., :k])
    delta = ((new - c[..., :k]) * st["S"][:k]) @ st["U"][:, :k].T
    return (out.float() + delta).to(out.dtype)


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
        MASK["m"] = att.to(dev)
        h = base(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        last = h[torch.arange(len(bi)), att.sum(1).to(dev) - 1]
        lp = F.log_softmax(head(last).float(), -1).half().cpu()
        for r, k in enumerate(bi):
            out[k] = lp[r]
    return torch.stack(out)


LTRUE = {}


def recall(lp, name):
    LTRUE[name] = lp.float().gather(1, first[:, None]).squeeze(1).numpy()
    return (lp.float().argmax(1) == first).numpy()


def boot(x, y, n=2000):
    d = y.astype(float) - x.astype(float)
    r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() * 100 for _ in range(n)]
    return d.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


ok = {"unedited": recall(logprobs(prompts), "unedited")}
t0 = a.targets.split(",")[0]
m0, i0, k0 = module_of(t0)
with edited(Target(t0, i0, k0, m0), a.rho, "top", 0):
    ok[f"LASER {t0} rho {a.rho}"] = recall(logprobs(prompts), f"LASER {t0} rho {a.rho}")

shares = {}
for name in a.targets.split(","):
    mod, i, kind = module_of(name)
    W = mod.weight.data.float()
    W = W if W.is_cuda else W.cpu()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    d = mod.weight.device
    st = dict(U=U[:, :K].contiguous().to(d), S=S[:K].contiguous().to(d), Vh=Vh[:K].contiguous().to(d), mode="stats",
              sum_c=torch.zeros(K, device=d), sum_sq=torch.zeros(K, device=d), count=torch.zeros((), device=d))
    h = mod.register_forward_hook(hook)
    STATE[mod] = st
    logprobs([prompts[j] for j in sel])
    st["cbar"] = st["sum_c"] / st["count"]
    for k in ks:
        const = float(((st["cbar"][:k] * st["S"][:k]) ** 2).sum())
        total = float(st["sum_sq"][:k].sum() / st["count"])
        shares[(name, k)] = const / total
    for k in ks:
        for mode in ("zero", "mean"):
            st.update(mode=mode, k=k)
            ok[f"{name} top-{k} {mode}"] = recall(logprobs(prompts), f"{name} top-{k} {mode}")
    h.remove()
    STATE.pop(mod)
    say(f"{name}: sigma_1..3 = {', '.join(f'{v:.1f}' for v in S[:3].tolist())}; mean of v_1.x = {st['cbar'][0]:.3f}; "
        "const_share " + ", ".join(f"top-{k} {shares[(name, k)]:.3f}" for k in ks))

base_ok = ok["unedited"][rep]
say(f"\nReport half ({len(rep)} facts), recall %; CIs are method - unedited")
rows = []
for name, v in ok.items():
    m_, lo, hi = boot(base_ok, v[rep])
    dl = float((LTRUE[name][rep] - LTRUE["unedited"][rep]).mean())
    rows.append(dict(method=name, recall=v[rep].mean() * 100, minus_unedited=m_, lo=lo, hi=hi, dlogp_true=dl))
    say(f"  {name:40s} {v[rep].mean() * 100:6.2f}   vs unedited {m_:+6.2f} [{lo:+.2f}, {hi:+.2f}]   "
        f"change in log p(true) {dl:+.3f}")
Path(f"{a.out}.json").write_text(json.dumps(dict(model=a.model, targets=a.targets, rho=a.rho, ks=ks, rows=rows,
                                                 const_share={f"{n}|{k}": v for (n, k), v in shares.items()}),
                                            default=float))
say("MEANAB_OK " + a.out)
