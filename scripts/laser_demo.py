"""Type a prompt, see what LASER does to the next word: reordering, not new knowledge.

For each prompt it prints the top-k next tokens of three versions of the same model:
  unedited | prior-subtracted (no weight change: subtract tau x the model's average next-token log-prob) | LASER
and, with --answer, where that answer ranks in each. Deterministic: greedy scores only, no sampling.

The average next-token distribution (the "prior") is computed once over 500 CounterFact prompts from the
select half (shuffle seed 0, as in every other language script) and cached in results/.

  uv run python scripts/laser_demo.py --answer " Paris" "The Eiffel Tower is located in the city of"
  uv run python scripts/laser_demo.py            # no prompt: interactive, type prompts (answer after '|')
                                                 #   e.g.  Toko Yasuda plays the | guitar
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("prompts", nargs="*")
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--target", default="layers.23.mlp_in", help="the edit chosen on the select half for Pythia-1.4B")
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--tau", type=float, default=0.4)
ap.add_argument("--answer", default=None, help="token to track, with its leading space, e.g. ' Paris'")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--prior-prompts", type=int, default=500)
a = ap.parse_args()
dev = pick_device()
torch.manual_seed(0)

from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev != "cpu" else None).eval().to(dev)
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
i, kind = int(a.target.split(".")[1]), a.target.split(".")[2]
mlp = layers[i].mlp
mod = {"mlp_in": getattr(mlp, "dense_h_to_4h", None) or getattr(mlp, "fc_in", None),
       "mlp_out": getattr(mlp, "dense_4h_to_h", None) or getattr(mlp, "fc_out", None)}[kind]
target = Target(a.target, i, kind, mod)


@torch.no_grad()
def logprobs(text):
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=dev)
    return F.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1).cpu()


cache = Path("results") / f"prior_{a.model.split('/')[-1]}_{a.prior_prompts}.pt"
if cache.exists():
    prior = torch.load(cache)
else:
    from datasets import load_dataset
    print(f"computing the average next-token distribution over {a.prior_prompts} prompts (once)...", flush=True)
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train").shuffle(seed=0).select(range(a.prior_prompts))
    lp = torch.stack([logprobs(r["prompt"]) for r in ds])
    prior = torch.logsumexp(lp, 0) - torch.log(torch.tensor(float(len(lp))))
    cache.parent.mkdir(exist_ok=True)
    torch.save(prior, cache)


def describe(scores, ans):
    p = scores.softmax(-1)
    v, ix = p.topk(a.k)
    out = "  ".join(f"{tok.decode([int(j)])!r} {float(q) * 100:4.1f}%" for q, j in zip(v, ix))
    if ans is not None:
        r = int((scores > scores[ans]).sum()) + 1
        out = f"answer rank {r:>4} ({float(p[ans]) * 100:4.1f}%) | " + out
    return out


def run(prompt, answer):
    ans = None
    if answer:
        answer = answer if answer.startswith(" ") else " " + answer
        full, base = tok(prompt + answer, add_special_tokens=False)["input_ids"], tok(prompt, add_special_tokens=False)["input_ids"]
        ans = full[len(base)] if len(full) > len(base) else tok(answer, add_special_tokens=False)["input_ids"][0]
    lp0 = logprobs(prompt)
    with edited(target, a.rho, "top", 0):
        lp1 = logprobs(prompt)
    print(f"\n\"{prompt}\"" + (f"  → expected {answer!r}" if answer else ""))
    print(f"  unedited        {describe(lp0, ans)}")
    print(f"  prior-subtract  {describe(lp0 - a.tau * prior, ans)}")
    print(f"  LASER           {describe(lp1, ans)}")


print(f"{a.model}: LASER = keep the top {a.rho:g} of the rank of {a.target}; prior subtraction tau {a.tau}", flush=True)
if a.prompts:
    for p in a.prompts:
        run(p, a.answer)
else:
    print("Type a prompt (optionally '| answer'); empty line to quit.")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        p, _, ans = line.partition("|")
        run(p.strip(), ans.strip() or None)
