"""Feature 6 FINAL gate: end-to-end false-hit reduction with the REAL locked judge.

Measures the shipped 70B/cot judge's reuse rate (on true-dup danger-band pairs)
and block rate (on look-alike danger-band pairs) on a larger sample, then projects
to the full 4,000-pair traffic structure (exact subpopulation counts from Feature 1/3)
to report the real false-hit reduction and savings retention.
"""
import json
import os
import time
import numpy as np
from groq import Groq

from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached
from cacheguard.judge import Judge

LOW, HIGH = 0.80, 0.93
PER_LABEL = 40
ANSWER_CACHE = ".answers_cache.json"

# exact counts from the 4,000-pair MiniLM run (Feature 1 / Feature 3):
DANGER_DUP, DANGER_NONDUP = 665, 426     # danger-band (0.80-0.93)
HIGH_FALSE, HIGH_CORRECT = 79, 476       # high band (>=0.93), judge not involved
NAIVE_FALSE, NAIVE_CORRECT = 505, 1141   # naive cache @0.80

client = Groq(api_key=os.environ["GROQ_API_KEY"])
judge = Judge(client=client)  # shipped default: 70B / cot


def call_gen(q, retries=5):
    for a in range(retries):
        try:
            r = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": f"Answer clearly in 1-2 sentences: {q}"}],
                temperature=0.0, max_tokens=120)
            return r.choices[0].message.content.strip()
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(2 ** a); continue
            raise


rows = load_qqp(limit=4000)
q1s = [r[0] for r in rows]; q2s = [r[1] for r in rows]; dups = [bool(r[2]) for r in rows]
emb = Embedder("all-MiniLM-L6-v2")
v1 = _encode_cached(emb, q1s, ".emb_cache"); v2 = _encode_cached(emb, q2s, ".emb_cache")


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


dup_b, nd_b = [], []
for i in range(len(rows)):
    s = cos(v1[i], v2[i])
    if LOW <= s < HIGH:
        (dup_b if dups[i] else nd_b).append(i)
sample = dup_b[:PER_LABEL] + nd_b[:PER_LABEL]

answers = json.load(open(ANSWER_CACHE)) if os.path.exists(ANSWER_CACHE) else {}
for i in sample:
    if str(i) not in answers:
        answers[str(i)] = call_gen(q1s[i]); time.sleep(1.0)
        json.dump(answers, open(ANSWER_CACHE, "w"))
print(f"answers ready; judging {len(sample)} danger-band pairs", flush=True)

reuse_dup = block_nd = 0
for n, i in enumerate(sample):
    verdict = judge.are_equivalent(q2s[i], q1s[i], answers[str(i)])  # True => reuse
    if dups[i] and verdict:
        reuse_dup += 1
    if not dups[i] and not verdict:
        block_nd += 1
    time.sleep(1.5)
    if (n + 1) % 20 == 0:
        print(f"  {n+1}/{len(sample)}", flush=True)

reuse_rate = reuse_dup / PER_LABEL        # of true dups, fraction correctly reused
block_rate = block_nd / PER_LABEL         # of look-alikes, fraction correctly blocked

# project measured rates onto the full traffic structure
safety_false = HIGH_FALSE + DANGER_NONDUP * (1 - block_rate)
safety_correct = HIGH_CORRECT + DANGER_DUP * reuse_rate
reduction = (NAIVE_FALSE - safety_false) / NAIVE_FALSE
retention = safety_correct / NAIVE_CORRECT

print("---FEATURE 6 END-TO-END GATE---")
print(f"measured judge: reuse {reuse_rate:.0%} of true dups, block {block_rate:.0%} of look-alikes "
      f"(n={PER_LABEL} each)")
print(f"naive cache : {NAIVE_FALSE} wrong, {NAIVE_CORRECT} correct hits")
print(f"safety cache: {safety_false:.0f} wrong, {safety_correct:.0f} correct hits")
print(f"false-hit reduction : {reduction:.1%} (target >= 50%)")
print(f"savings retention   : {retention:.1%} (target >= 80%)")
print(f"GATE PASS: {reduction >= 0.50 and retention >= 0.80}")
