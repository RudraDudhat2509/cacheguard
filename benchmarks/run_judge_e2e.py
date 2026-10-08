"""End-to-end gray-zone judge benchmark. QQP first 5000 pairs, MiniLM, band 0.80-0.93 (the shipped defaults).
Judge = the repo's own Judge class, only the model/client swapped (shipped default llama-3.3-70b-versatile returns 404 on this key).
250 gray-zone pairs per label (true duplicate / look-alike). Rates are projected onto the exact band counts of the 5000 pairs."""
import json, os, pathlib, sys, time
import numpy as np
for l in (pathlib.Path(os.environ["BENCH_ENV_FILE"]).read_text().splitlines() if os.environ.get("BENCH_ENV_FILE") else []):  # or just export OPEN_API_KEY / GROQ_API_KEY
    if "=" in l and not l.startswith("#"):
        a, _, b = l.partition("="); os.environ[a.strip()] = b.strip().strip('"').strip("'")
from groq import Groq
from openai import OpenAI
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached
from cacheguard.embedder import Embedder
from cacheguard.judge import Judge

LOW, HIGH, PER = 0.80, 0.93, 150
rows = load_qqp(limit=5000)
q1 = [r[0] for r in rows]; q2 = [r[1] for r in rows]; dup = np.array([r[2] for r in rows])
e = Embedder("all-MiniLM-L6-v2")
a = _encode_cached(e, q1, "benchmarks/.emb"); b = _encode_cached(e, q2, "benchmarks/.emb")
sim = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

# exact traffic structure of the 5000 pairs (judge not involved above HIGH)
hi = sim >= HIGH; band = (sim >= LOW) & (sim < HIGH); naive = sim >= LOW
HIGH_FALSE, HIGH_OK = int((hi & ~dup).sum()), int((hi & dup).sum())
BAND_DUP, BAND_NON = int((band & dup).sum()), int((band & ~dup).sum())
NAIVE_FALSE, NAIVE_OK = int((naive & ~dup).sum()), int((naive & dup).sum())
print(f"structure: high false/ok {HIGH_FALSE}/{HIGH_OK} | band dup/non {BAND_DUP}/{BAND_NON} | naive@0.80 false/ok {NAIVE_FALSE}/{NAIVE_OK}", flush=True)

rng = np.random.default_rng(0)
sd = rng.choice(np.where(band & dup)[0], 250, replace=False)[:PER]  # same seed/draw as the 250-pair run, so cached answers are reused
sn = rng.choice(np.where(band & ~dup)[0], 250, replace=False)[:PER]
sample = list(sd) + list(sn)

oai = OpenAI(api_key=os.environ["OPEN_API_KEY"])
ans_path = pathlib.Path("benchmarks/raw/answers.json")
answers = json.loads(ans_path.read_text()) if ans_path.exists() else {}
for i in sample:
    if str(i) not in answers:
        answers[str(i)] = oai.chat.completions.create(model="gpt-4o-mini", temperature=0, max_tokens=120,
            messages=[{"role": "user", "content": f"Answer clearly in 1-2 sentences: {q1[i]}"}]).choices[0].message.content.strip()
ans_path.write_text(json.dumps(answers))
print("answers ready", flush=True)

class Counting:
    """Wraps a chat client: counts exceptions (Judge swallows them as 'not equivalent') and times each call."""
    def __init__(self, c, sleep): self.c = c; self.errors = 0; self.lat = []; self.sleep = sleep; self.chat = self; self.completions = self
    def create(self, **kw):
        s = time.perf_counter()
        try: return self.c.chat.completions.create(**kw)
        except Exception: self.errors += 1; raise
        finally: self.lat.append((time.perf_counter() - s) * 1000); time.sleep(self.sleep)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5)
    return (c - r) / d, (c + r) / d

def run(label, client, model, sleep):
    cc = Counting(client, sleep); j = Judge(client=cc, model=model)
    reuse = block = 0
    for n, i in enumerate(sample):
        v = j.are_equivalent(q2[i], q1[i], answers[str(i)])
        reuse += bool(dup[i] and v); block += bool((not dup[i]) and (not v))
        if (n + 1) % 25 == 0: print(f"  [{label}] {n+1}/{len(sample)} judged, api errors so far {cc.errors}", flush=True)
        if n == 19 and cc.errors >= 10: print(f"  [{label}] ABORT: {cc.errors}/20 calls errored, results would be meaningless"); return
    ru, bl = reuse / PER, block / PER
    # projection + bootstrap on the two measured rates
    def proj(ru, bl):
        wrong = HIGH_FALSE + BAND_NON * (1 - bl); ok = HIGH_OK + BAND_DUP * ru
        return wrong, (NAIVE_FALSE - wrong) / NAIVE_FALSE, ok / NAIVE_OK
    w, red, ret = proj(ru, bl)
    r = np.random.default_rng(1); bs = np.array([proj(r.binomial(PER, ru) / PER, r.binomial(PER, bl) / PER) for _ in range(2000)])
    pc = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    lat = np.array(cc.lat)
    print(f"\n[{label}] judge errors (counted as 'block'): {cc.errors}/{len(sample)}")
    print(f"  measured: reuses {ru:.1%} of true dups {wilson(reuse, PER)}, blocks {bl:.1%} of look-alikes {wilson(block, PER)} (n={PER} each)")
    print(f"  naive cache@0.80: {NAIVE_FALSE} wrong / {NAIVE_OK} correct.  with cacheguard: {w:.0f} wrong / {HIGH_OK + BAND_DUP*ru:.0f} correct")
    print(f"  wrong-answer reduction {red:.1%} [{pc(bs[:,1])[0]:.1%},{pc(bs[:,1])[1]:.1%}]   savings retained {ret:.1%} [{pc(bs[:,2])[0]:.1%},{pc(bs[:,2])[1]:.1%}]")
    print(f"  judge call latency ms p50 {np.percentile(lat,50):.0f} p95 {np.percentile(lat,95):.0f} (n={len(lat)}, includes network)", flush=True)

run("groq openai/gpt-oss-120b (free)", Groq(api_key=os.environ["GROQ_API_KEY"]), "openai/gpt-oss-120b", 0.5)
run("openai gpt-4o-mini", oai, "gpt-4o-mini", 0.0)
