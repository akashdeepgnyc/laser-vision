"""Prior subtraction vs LASER on named CounterFact facts (rows for the slides)."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from laser.edit import edited
from laser.models import Target, pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
ap.add_argument("--target", default="layers.23.mlp_in")
ap.add_argument("--rho", type=float, default=0.1)
ap.add_argument("--tau", type=float, default=0.4)
ap.add_argument("--prior-prompts", type=int, default=500)
ap.add_argument("--subjects", default="Pierre Guyotat;Vermont Route 108;Ger van Elk;Vera Lynn;Kae Araki;"
                "Desmond O'Malley;Dominican Order;Dennis Franklin;Gabriel Piemonte")
a = ap.parse_args()
dev = pick_device()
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


ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
cache = Path("results") / f"prior_{a.model.split('/')[-1]}_{a.prior_prompts}.pt"
if cache.exists():
    prior = torch.load(cache)
else:
    sub = ds.shuffle(seed=0).select(range(a.prior_prompts))
    lp = torch.stack([logprobs(r["prompt"]) for r in sub])
    prior = torch.logsumexp(lp, 0) - torch.log(torch.tensor(float(len(lp))))
    cache.parent.mkdir(exist_ok=True)
    torch.save(prior, cache)


def cell(scores, ans):
    p = scores.softmax(-1)
    r = int((scores > scores[ans]).sum()) + 1
    top = int(scores.argmax())
    return f"rank {r:>4} ({float(p[ans]) * 100:4.1f}%), top-1 {tok.decode([top])!r}"


want = set(s.strip() for s in a.subjects.split(";"))
print(f"{a.model}: LASER {a.target} rho {a.rho}; prior subtraction tau {a.tau}\n", flush=True)
for r in ds:
    if r["subject"] not in want:
        continue
    prompt, answer = r["prompt"], r["target_true"]
    answer = answer if answer.startswith(" ") else " " + answer
    full, base = tok(prompt + answer, add_special_tokens=False)["input_ids"], tok(prompt, add_special_tokens=False)["input_ids"]
    ans = full[len(base)] if len(full) > len(base) else tok(answer, add_special_tokens=False)["input_ids"][0]
    lp0 = logprobs(prompt)
    with edited(target, a.rho, "top", 0):
        lp1 = logprobs(prompt)
    print(f'"{prompt}" -> {answer!r}')
    print(f"  unedited        {cell(lp0, ans)}")
    print(f"  prior-subtract  {cell(lp0 - a.tau * prior, ans)}")
    print(f"  LASER           {cell(lp1, ans)}", flush=True)
print("ROWS_OK")
