"""Why does LASER help a language model? What the edit does to the next-token distribution.

Takes the best LASER edit from a llm_laser.py sweep and compares the model's next-token
predictions after each CounterFact prompt, before vs after the edit:

1. What the top-1 prediction is: the true object, a function word (" the", " a", ",", ...), or
   something else. Hypothesis: the unedited model often falls back on generic, frequent tokens,
   and the edit removes that fallback.
2. Frequency bias, measured on the whole vocabulary: the model's "prior" for each token = its average
   log-probability over all prompts. If the edit removes a generic bias toward frequent tokens, the
   change in log-probability per token should be NEGATIVELY correlated with that prior.
3. The 25 tokens the edit suppresses most and boosts most.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

FUNCTION_WORDS = {"the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "for", "by", "with", "from", "as",
                  "is", "was", "be", "it", "its", "his", "her", "their", "this", "that", "which", "who", "not",
                  ",", ".", ":", ";", "-", "'", '"', "(", ")", "\n", "also", "one", "first", "both", "two"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--n", type=int, default=8000)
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
print(f"edit: {a.target} rho {a.rho}", flush=True)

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
    facts = [(f"Fact {k} is about", f" thing{rng.integers(0, 9)}") for k in range(a.n)]
else:
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.n))
    facts = [(r["prompt"], r["target_true"] if r["target_true"].startswith(" ") else " " + r["target_true"]) for r in ds]
prompts = [encode(p) for p, _ in facts]
first = np.array([encode(p + t)[len(encode(p))] if len(encode(p + t)) > len(encode(p)) else encode(t)[0] for p, t in facts])
half = len(facts) // 2


@torch.no_grad()
def next_logprobs():
    """(n, vocab) float32 log-probabilities of the next token after each prompt (on CPU)."""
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
            out[k] = F.log_softmax(lg[r, len(prompts[k]) - 1], -1).cpu()
    return torch.stack(out)


lp0 = next_logprobs()
with edited(target, a.rho, "top", 0):
    lp1 = next_logprobs()
V = lp0.shape[1]
words = [decode(v) for v in range(V)]
is_fn = np.array([w.strip().lower() in FUNCTION_WORDS or w.strip() == "" for w in words])


def category(lp):
    top = lp.argmax(1).numpy()
    return np.where(top == first, "true object", np.where(is_fn[top], "function word", "other"))


rep = slice(half, len(facts))
c0, c1 = category(lp0)[rep], category(lp1)[rep]
tab = pd.DataFrame({"unedited": pd.Series(c0).value_counts(normalize=True) * 100,
                    "LASER": pd.Series(c1).value_counts(normalize=True) * 100}).fillna(0).round(1)
print("\nTop-1 prediction after the prompt (report half, % of prompts):")
print(tab.to_string())
moves = pd.crosstab(pd.Series(c0, name="unedited"), pd.Series(c1, name="LASER"))
print("\nWhere predictions moved (rows = unedited top-1 category, columns = after LASER; counts):")
print(moves.to_string())

prior = lp0.mean(0).numpy()
delta = (lp1 - lp0).mean(0).numpy()
keep = prior > np.quantile(prior, 0.5)
rho = float(np.corrcoef(pd.Series(prior[keep]).rank(), pd.Series(delta[keep]).rank())[0, 1])
print(f"\nSpearman(token prior, change in log-prob), top half of vocab by prior: {rho:+.3f}"
      "  (negative = the edit pushes probability away from tokens the model favours everywhere)")
p0 = lp0.exp().mean(0).numpy(); p1 = lp1.exp().mean(0).numpy()
fn_mass0, fn_mass1 = p0[is_fn].sum() * 100, p1[is_fn].sum() * 100
print(f"average probability on function words: {fn_mass0:.1f}% -> {fn_mass1:.1f}%")
ent0 = float(-(lp0.exp() * lp0).sum(1).mean()); ent1 = float(-(lp1.exp() * lp1).sum(1).mean())
print(f"average entropy of the next-token distribution: {ent0:.2f} -> {ent1:.2f} nats")
tp0 = float(lp0[torch.arange(len(first)), torch.tensor(first)].exp().mean() * 100)
tp1 = float(lp1[torch.arange(len(first)), torch.tensor(first)].exp().mean() * 100)
print(f"average probability on the true object's first token: {tp0:.2f}% -> {tp1:.2f}%")

order = np.argsort(delta)
tok_tab = pd.DataFrame(dict(token=[repr(words[v]) for v in np.r_[order[:25], order[-25:][::-1]]],
                            change=np.r_[delta[order[:25]], delta[order[-25:][::-1]]],
                            prior=np.r_[prior[order[:25]], prior[order[-25:][::-1]]],
                            which=["suppressed"] * 25 + ["boosted"] * 25))
tok_tab.to_csv(str(a.out) + "_tokens.csv", index=False)
pd.set_option("display.width", 160)
print("\nMost suppressed tokens (average change in log-prob; prior = average log-prob before):")
print(tok_tab[tok_tab.which == "suppressed"].head(15).round(2).to_string(index=False))
print("\nMost boosted tokens:")
print(tok_tab[tok_tab.which == "boosted"].head(15).round(2).to_string(index=False))
json.dump(dict(target=a.target, rho=a.rho, spearman_prior_delta=rho, fn_mass=[float(fn_mass0), float(fn_mass1)],
               entropy=[ent0, ent1], true_prob=[tp0, tp1], categories=tab.to_dict()),
          open(str(a.out) + "_summary.json", "w"), indent=1)
print("VOCAB_OK", a.out)
