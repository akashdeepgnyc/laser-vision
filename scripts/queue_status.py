"""Where is the Mac queue? Reads the log files and estimates when each step finishes."""
import ast, datetime as dt, os, re
R = "results"
RUNS = ["lora16_a16", "lora16_a8", "lora4", "lora64", "vitb16_dp3", "vitb16_dp10"]
DEFAULT_EPOCH_MIN = {"lora": 10.5, "vitb16": 17.0}
INTERP_MIN, LOGITADJ_MIN, RANK_MIN = 20, 20, 15

def read(p):
    try: return open(os.path.join(R, p)).read()
    except FileNotFoundError: return None

now, t, rows = dt.datetime.now(), dt.datetime.now(), []
for n in RUNS:
    ft, ci = read(f"log_ft_{n}.txt"), read(f"log_ci_{n}.txt")
    epochs = [ast.literal_eval(l) for l in (ft or "").splitlines() if l.startswith("{'epoch'")]
    per = epochs[-1]["minutes"] if epochs else DEFAULT_EPOCH_MIN["lora" if n.startswith("lora") else "vitb16"]
    if ci and "INTERP_OK" in ci:
        rows.append((n, "done", "")); continue
    if ft and "FINETUNE_OK" in ft:
        left, state = INTERP_MIN, "analysis running" if ci else "analysis next"
    elif epochs or ft:
        left, state = (10 - len(epochs)) * per + INTERP_MIN, f"training, epoch {len(epochs)}/10 done"
    else:
        left, state = 10 * per + INTERP_MIN, "waiting"
    t += dt.timedelta(minutes=left)
    rows.append((n, state, t.strftime("%a %H:%M")))
for n, f, mins, ok in [("logit adjustment (LM)", "log_logitadj14.txt", LOGITADJ_MIN, "LOGITADJ_OK"),
                       ("rank vs frequency (LM)", "log_rank14.txt", RANK_MIN, "RANK_OK")]:
    s = read(f)
    if s and ok in s: rows.append((n, "done", "")); continue
    t += dt.timedelta(minutes=mins)
    rows.append((n, "running" if s else "waiting", t.strftime("%a %H:%M")))
newest = max((os.path.getmtime(os.path.join(R, f)) for f in os.listdir(R) if f.startswith("log_")), default=0)
idle = (now.timestamp() - newest) / 60
print(f"now {now:%a %H:%M}   (newest log written {idle:.0f} min ago{'  <- check it is still running!' if idle > 25 else ''})\n")
print(f"{'step':26s} {'state':30s} est. finish")
for n, s, e in rows:
    print(f"{n:26s} {s:30s} {e}")
