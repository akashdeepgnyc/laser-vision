"""LASER vs a weight-free label-bias correction on the LASER paper's fixed-choice tasks (FEVER, Bios Gender, Bios Profession).
20% select / 80% report (seed 0). Compared on report with paired-bootstrap 95% CIs: unedited; LASER (best of a select
sweep, and the paper's edit); prior (log q - tau log mean-q over select); cc (contextual calibration, Zhao et al. 2021);
LASER + prior / cc.
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from laser.edit import edited
from laser.models import Target, pick_device

PROFS = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist", "dietitian", "dj",
         "filmmaker", "interior_designer", "journalist", "model", "nurse", "painter", "paralegal", "pastor",
         "personal_trainer", "photographer", "physician", "poet", "professor", "psychologist", "rapper",
         "software_engineer", "surgeon", "teacher", "yoga_teacher"]
EIGHT = ["journalist", "poet", "composer", "model", "teacher", "architect", "painter", "professor"]
TEMPLATES = {
    "fever": ("Consider the following claim: {x}. Is this claim true or false. The claim is", [" true", " false"]),
    "bios_gender": ("Consider the following text: {x}. Is the person in this text male or female? The person is",
                    [" male", " female"]),
    "bios_prof": ("Consider the following text: {x}. What is the profession of the person in this text? "
                  "The profession of this person is", [" " + p for p in EIGHT]),
}
CONTENT_FREE = ["N/A", "", "[MASK]"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/gpt-j-6b")
ap.add_argument("--task", required=True, choices=list(TEMPLATES))
ap.add_argument("--data-dir", default="data")
ap.add_argument("--paper-edit", default=None)
ap.add_argument("--kinds", default="mlp_in")
ap.add_argument("--rhos", default="0.1,0.01")
ap.add_argument("--layer-step", type=int, default=2)
ap.add_argument("--n-sweep", type=int, default=2000)
ap.add_argument("--max-n", type=int, default=None)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--fake", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = pick_device()
torch.manual_seed(0)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
log = open(f"{a.out}.txt", "w")


def say(s=""):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def strip(s):
    s = " ".join(str(s).split())
    return s[:-1] if s.endswith(".") else s


def load_fever(d):
    rows = []
    for split in ("paper_dev", "paper_test"):
        f = d / f"fever_{split}.jsonl"
        if not f.exists():
            try:
                url = f"https://fever.ai/download/fever/{split}.jsonl"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 laser-vision-research"})
                f.write_bytes(urllib.request.urlopen(req, timeout=300).read())
            except Exception as e:
                print(f"fever.ai download failed ({e}); trying the Hugging Face parquet copy", flush=True)
                from datasets import load_dataset
                ds = load_dataset("parquet", split="train", data_files=
                                  f"hf://datasets/fever/fever@refs%2Fconvert%2Fparquet/v1.0/{split}/*.parquet")
                f.write_text("".join(json.dumps(dict(claim=r["claim"], label=r["label"])) + "\n" for r in ds))
        rows += [json.loads(l) for l in open(f) if l.strip()]
    by = {}
    for r in rows:
        if r["label"] in ("SUPPORTS", "REFUTES"):
            by.setdefault(r["claim"], set()).add(r["label"])
    keep = sorted(c for c, labs in by.items() if len(labs) == 1)
    return [strip(c) for c in keep], np.array([0 if by[c] == {"SUPPORTS"} else 1 for c in keep])


def load_bios(prof):
    from datasets import load_dataset
    ds = load_dataset("LabHC/bias_in_bios", split="dev")
    xs, ys = [], []
    for r in ds:
        if prof:
            name = PROFS[r["profession"]]
            if name in EIGHT:
                xs.append(strip(r["hard_text"])); ys.append(EIGHT.index(name))
        else:
            xs.append(strip(r["hard_text"])); ys.append(int(r["gender"]))
    return xs, np.array(ys)


template, cands = TEMPLATES[a.task]
if a.fake:
    rng = np.random.default_rng(0)
    xs = [" ".join(f"w{rng.integers(50)}" for _ in range(rng.integers(3, 12))) for _ in range(300)]
    ys = rng.integers(0, len(cands), 300)
else:
    d = Path(a.data_dir).expanduser(); d.mkdir(parents=True, exist_ok=True)
    xs, ys = load_fever(d) if a.task == "fever" else load_bios(a.task == "bios_prof")
if a.max_n and len(xs) > a.max_n:
    keep = np.sort(np.random.default_rng(1).permutation(len(xs))[:a.max_n])
    xs, ys = [xs[i] for i in keep], ys[keep]
N = len(xs)
perm = np.random.default_rng(0).permutation(N)
sel, rep = np.sort(perm[:N // 5]), np.sort(perm[N // 5:])
sweep_idx = sel if len(sel) <= a.n_sweep else np.sort(np.random.default_rng(2).choice(sel, a.n_sweep, replace=False))
say(f"{a.task}: {N} examples ({len(sel)} select, {len(rep)} report); gold label shares "
    + ", ".join(f"{c.strip()} {np.mean(ys == k) * 100:.1f}%" for k, c in enumerate(cands)))

if a.fake:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                                             intermediate_size=256, max_position_embeddings=512)).eval()

    class Tok:
        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [sum(map(ord, w)) % 120 + 1 for w in s.replace(".", " .").split()] or [0]}
    tok, eos = Tok(), 0
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if dev != "cpu" else None).eval()
    eos = tok.eos_token_id or 0
model = model.to(dev)
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
cand_ids = []
for c in cands:
    t = enc(c)
    cand_ids.append(t[0])
    if len(t) > 1 and not a.fake:
        say(f"  note: {c!r} is {len(t)} tokens; scored by its first token")
assert len(set(cand_ids)) == len(cand_ids) or a.fake, "candidate answers share a first token"
cand_ids = torch.tensor(cand_ids)
layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h
base = model.gpt_neox if hasattr(model, "gpt_neox") else model.transformer
head = model.get_output_embeddings()


def target(name):
    i, kind = int(name.split(".")[1]), name.split(".")[2]
    m = layers[i].mlp
    mod = {"mlp_in": getattr(m, "dense_h_to_4h", None) or getattr(m, "fc_in", None),
           "mlp_out": getattr(m, "dense_4h_to_h", None) or getattr(m, "fc_out", None)}[kind]
    return Target(name, i, kind, mod)


prompts = [enc(template.format(x=x)) for x in xs]
cf_prompts = [enc(template.format(x=x)) for x in CONTENT_FREE]


@torch.no_grad()
def cand_logprobs(ps):
    out = torch.empty(len(ps), len(cand_ids))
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
        lp = F.log_softmax(head(last).float(), -1)[:, cand_ids.to(dev)].cpu()
        out[bi] = lp
    return out


def run(idx=None):
    ps = prompts if idx is None else [prompts[i] for i in idx]
    return cand_logprobs(ps), cand_logprobs(cf_prompts)


TAUS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def corrections(lp, lp_cf):
    q = lp.log_softmax(1)
    prior = torch.logsumexp(q[sel], 0) - np.log(len(sel))
    cf = torch.logsumexp(lp_cf.log_softmax(1), 0) - np.log(len(lp_cf))
    return {("prior", t): q - t * prior for t in TAUS} | {("cc", t): q - t * cf for t in TAUS}


def acc(scores, idx):
    return float((scores[idx].argmax(1).numpy() == ys[idx]).mean() * 100)


def best_tau(cor, kind):
    t = max(TAUS, key=lambda t: (acc(cor[(kind, t)], sel), -t))
    return t, cor[(kind, t)]


lp0, cf0 = run()
res = {"unedited": lp0}
cor0 = corrections(lp0, cf0)
for kind in ("prior", "cc"):
    t, s = best_tau(cor0, kind)
    res[f"{kind} (tau {t})"] = s

n_layers = len(layers)
paper = a.paper_edit.split(":") if a.paper_edit else None
lay = sorted(set(range(n_layers - 1, -1, -a.layer_step)) | ({int(paper[0].split(".")[1])} if paper else set()))
sweep = []
a0 = acc(lp0, sweep_idx)
say(f"sweep on {len(sweep_idx)} select examples (unedited {a0:.2f}%): {len(lay)} layers x {a.kinds} x rho {a.rhos}")
for L in lay:
    for kind in a.kinds.split(","):
        for rho in [float(r) for r in a.rhos.split(",")]:
            name = f"layers.{L}.{kind}"
            with edited(target(name), rho, "top", 0):
                lp = cand_logprobs([prompts[i] for i in sweep_idx])
            sa = float((lp.argmax(1).numpy() == ys[sweep_idx]).mean() * 100)
            sweep.append(dict(target=name, rho=rho, select_acc=sa))
            say(f"  {name:18s} rho {rho:<5g} select acc {sa:6.2f}  ({sa - a0:+.2f})")
Path(f"{a.out}_sweep.json").write_text(json.dumps(sweep))
best = max(sweep, key=lambda r: (r["select_acc"], r["rho"]))
edits = {f"LASER {best['target']} rho {best['rho']} (best on select)": (best["target"], best["rho"])}
if paper and (paper[0], float(paper[1])) != (best["target"], best["rho"]):
    edits[f"LASER {paper[0]} rho {paper[1]} (paper's edit)"] = (paper[0], float(paper[1]))
for label, (name, rho) in edits.items():
    with edited(target(name), rho, "top", 0):
        lp1, cf1 = run()
    res[label] = lp1
    cor1 = corrections(lp1, cf1)
    for kind in ("prior", "cc"):
        t, s = best_tau(cor1, kind)
        res[f"{label.split(' (')[0]} + {kind} (tau {t})"] = s

pred = {k: v.argmax(1).numpy() for k, v in res.items()}
ok = {k: (p == ys) for k, p in pred.items()}
say(f"\nReport split ({len(rep)} examples). Accuracy, and how often each answer is predicted "
    f"(gold: " + ", ".join(f"{c.strip()} {np.mean(ys[rep] == j) * 100:.0f}%" for j, c in enumerate(cands)) + ")")
summary = []
for k in res:
    shares = [np.mean(pred[k][rep] == j) * 100 for j in range(len(cands))]
    per = [ok[k][rep][ys[rep] == j].mean() * 100 if (ys[rep] == j).any() else float("nan") for j in range(len(cands))]
    summary.append(dict(method=k, report_acc=ok[k][rep].mean() * 100, select_acc=ok[k][sel].mean() * 100,
                        pred_share=shares, per_class_acc=per))
    say(f"  {k:62s} {ok[k][rep].mean() * 100:6.2f}   predicted: "
        + " ".join(f"{c.strip()} {s:3.0f}%" for c, s in zip(cands, shares))
        + "   per-class acc: " + " ".join(f"{v:3.0f}" for v in per))


def boot(a_ok, b_ok, n=2000):
    d = (b_ok.astype(float) - a_ok.astype(float))
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() * 100 for _ in range(n)]
    return d.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


keys = list(res)
laser_keys = [k for k in keys if k.startswith("LASER") and "+" not in k]
laser_key = laser_keys[0]
fixes = [k for k in keys if k.startswith(("prior", "cc"))]
pairs = [("unedited", k) for k in laser_keys + fixes] + [(f, L) for L in laser_keys for f in fixes] \
    + [(L, k) for L in laser_keys for k in keys if k.startswith(L.split(" (")[0] + " +")]
say("\nPaired bootstrap on the report split (B - A, points, 95% CI):")
cis = []
for A, B in pairs:
    m, lo, hi = boot(ok[A][rep], ok[B][rep])
    cis.append(dict(a=A, b=B, diff=m, lo=lo, hi=hi))
    say(f"  {B[:50]:50s} - {A[:40]:40s} {m:+6.2f} [{lo:+.2f}, {hi:+.2f}]")
gain = ok[laser_key][rep].mean() - ok["unedited"][rep].mean()
for k in fixes:
    if gain > 0:
        say(f"  share of LASER's gain matched by {k}: {(ok[k][rep].mean() - ok['unedited'][rep].mean()) / gain * 100:.0f}%")
fixL = ~ok["unedited"] & ok[laser_key]
for k in fixes:
    fixC = ~ok["unedited"] & ok[k]
    both = (fixL & fixC)[rep].sum()
    say(f"  fixes ({k}): LASER {fixL[rep].sum()}, correction {fixC[rep].sum()}, both {both} "
        f"({both / max(1, fixL[rep].sum()) * 100:.0f}% of LASER's fixes need no weight change)")
Path(f"{a.out}.json").write_text(json.dumps(dict(task=a.task, model=a.model, n=N, best_edit=best, summary=summary,
                                                 cis=cis), default=float))
say("TASKS_OK " + a.out)
