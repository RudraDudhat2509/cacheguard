"""Feature 6 gate: real free judge accuracy in the danger band, + latency.

Validates the SHIPPED Judge on realistic cached answers:
  1. pick QQP pairs whose similarity lands in the danger band (0.80-0.93),
  2. generate a real answer to question A with the free 70B model
     (a realistic-quality cached answer, not a hasty one-liner),
  3. ask the shipped Judge whether that answer also answers near-miss B,
  4. compare to the human duplicate label.

Also measures per-stage latency (local embedding vs the judge LLM call).
Calls are spaced to respect Groq free-tier rate limits.
"""
import os
import time
import numpy as np
from groq import Groq

from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached
from cacheguard.judge import Judge

LOW, HIGH = 0.80, 0.93
PER_LABEL = 25
SLEEP = 2.0
GEN_MODEL = "llama-3.3-70b-versatile"

client = Groq(api_key=os.environ["GROQ_API_KEY"])
judge = Judge(client=client)  # defaults to llama-3.3-70b-versatile


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def answer_for(question):
    r = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": f"Answer clearly in 1-2 sentences: {question}"}],
        temperature=0.0, max_tokens=120,
    )
    return r.choices[0].message.content.strip()


rows = load_qqp(limit=4000)
q1s = [r[0] for r in rows]
q2s = [r[1] for r in rows]
dups = [bool(r[2]) for r in rows]
emb = Embedder("all-MiniLM-L6-v2")
v1 = _encode_cached(emb, q1s, ".emb_cache")
v2 = _encode_cached(emb, q2s, ".emb_cache")

# embedding latency (local, CPU): time encoding a single fresh query a few times
emb_times = []
for q in q2s[:20]:
    t = time.time()
    emb.encode([q])
    emb_times.append((time.time() - t) * 1000)
emb_p50 = sorted(emb_times)[len(emb_times) // 2]

dup_band, nondup_band = [], []
for i in range(len(rows)):
    s = cos(v1[i], v2[i])
    if LOW <= s < HIGH:
        (dup_band if dups[i] else nondup_band).append(i)

sample = dup_band[:PER_LABEL] + nondup_band[:PER_LABEL]
print(f"danger-band pairs: {len(dup_band)} dup, {len(nondup_band)} non-dup; "
      f"testing {len(sample)}", flush=True)

correct = served_dup = blocked_nondup = 0
judge_times = []
for n, i in enumerate(sample):
    try:
        ans = answer_for(q1s[i])
        time.sleep(SLEEP)
        t = time.time()
        verdict = judge.are_equivalent(q2s[i], q1s[i], ans)
        judge_times.append((time.time() - t) * 1000)
        time.sleep(SLEEP)
    except Exception as e:
        print("err", str(e)[:60], flush=True)
        verdict = False
    if verdict == dups[i]:
        correct += 1
    if dups[i] and verdict:
        served_dup += 1
    if not dups[i] and not verdict:
        blocked_nondup += 1
    if (n + 1) % 10 == 0:
        print(f"  {n+1}/{len(sample)} done, running acc {correct/(n+1):.2f}", flush=True)

acc = correct / len(sample)
recall = served_dup / max(1, len(dup_band[:PER_LABEL]))
block = blocked_nondup / max(1, len(nondup_band[:PER_LABEL]))
jt = sorted(judge_times)
j_p50 = jt[len(jt) // 2] if jt else 0
j_p95 = jt[int(len(jt) * 0.95)] if jt else 0

print("---ACCURACY GATE---")
print(f"judge accuracy (danger band): {acc:.1%} (target >= 80%)")
print(f"  correctly reuses true dups : {recall:.1%}")
print(f"  correctly blocks look-alikes: {block:.1%}")
print(f"GATE PASS: {acc >= 0.80}")
print("---LATENCY---")
print(f"local embedding (per query): {emb_p50:.1f} ms (p50)")
print(f"judge call (70B Groq)      : {j_p50:.0f} ms p50 / {j_p95:.0f} ms p95")
print("note: hits & misses skip the judge; only danger-band queries pay it.")
