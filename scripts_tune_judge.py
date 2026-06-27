"""Judge config sweep: find the best (model x prompt) for danger-band accuracy.

Fixes one balanced danger-band sample, pre-generates the cached answers ONCE,
then runs every judge configuration against the same inputs and ranks them.
Rate-limit errors are retried (never silently counted as NO).
"""
import json
import os
import time
import numpy as np
from groq import Groq

from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached

LOW, HIGH = 0.80, 0.93
PER_LABEL = 12          # 12 dup + 12 non-dup = 24 pairs
MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"]
ANSWER_CACHE = ".answers_cache.json"

client = Groq(api_key=os.environ["GROQ_API_KEY"])


def call(model, messages, max_tokens=80, retries=5):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0, max_tokens=max_tokens
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("rate limited after retries")


def parse(text):
    lines = [ln.strip() for ln in text.upper().splitlines() if ln.strip()]
    return bool(lines) and lines[-1].startswith("YES")


# ---- prompt styles: each returns (system, user) ----
_FEWSHOT = (
    "Examples:\n"
    "new:'refund policy for the US?' cached:'refund policy for Europe?' -> NO (different region)\n"
    "new:'how do i reset my password' cached:'how can i reset my password' -> YES (same intent)\n"
    "new:'distance to the moon' cached:'distance to the sun' -> NO (different object)\n"
    "new:'capital of France' cached:'what is the capital of France' -> YES (same question)\n"
)

def p_minimal(nq, cq, ans):
    return ("Reply with only YES or NO.",
            f"New question: {nq}\nCached answer: {ans}\n"
            "Does the cached answer correctly answer the new question? YES or NO.")

def p_fewshot(nq, cq, ans):
    return ("You judge if a cached answer can be reused for a new question. "
            "Reply only YES or NO. Say NO if any specific detail differs.\n" + _FEWSHOT,
            f"New question: {nq}\nCached question: {cq}\nCached answer: {ans}\n"
            "Reuse the cached answer? YES or NO.")

def p_cot(nq, cq, ans):
    return ("You judge if a cached answer can be reused for a new question. "
            "Say NO if any specific detail differs.\n" + _FEWSHOT +
            "Think in ONE short sentence, then on a new final line write only YES or NO.",
            f"New question: {nq}\nCached question: {cq}\nCached answer: {ans}\nReuse it?")

def p_qequiv(nq, cq, ans):
    return ("You decide if two questions are asking the same thing such that one "
            "answer serves both. Reply only YES or NO. Say NO if any specific detail "
            "differs (region, time, quantity, entity).\n" + _FEWSHOT,
            f"Question A: {cq}\nQuestion B: {nq}\n"
            "Would one correct answer serve BOTH questions? YES or NO.")

PROMPTS = {"minimal": p_minimal, "fewshot": p_fewshot, "cot": p_cot, "qequiv": p_qequiv}


def main():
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
    print(f"sample: {len(sample)} danger-band pairs ({PER_LABEL} dup + {PER_LABEL} non-dup)", flush=True)

    # pre-generate cached answers once (70b), cache to disk
    answers = {}
    if os.path.exists(ANSWER_CACHE):
        answers = json.load(open(ANSWER_CACHE))
    for i in sample:
        key = str(i)
        if key not in answers:
            answers[key] = call("llama-3.3-70b-versatile",
                                [{"role": "user", "content": f"Answer clearly in 1-2 sentences: {q1s[i]}"}],
                                max_tokens=120)
            time.sleep(1.0)
            json.dump(answers, open(ANSWER_CACHE, "w"))
    print("cached answers ready", flush=True)

    # probe models, drop any that error
    live = []
    for m in MODELS:
        try:
            call(m, [{"role": "user", "content": "say OK"}], max_tokens=3)
            live.append(m)
        except Exception as e:
            print(f"skip {m}: {str(e)[:50]}", flush=True)
    print(f"live models: {live}", flush=True)

    results = []
    for model in live:
        for pname, builder in PROMPTS.items():
            correct = reuse_dup = block_nd = used = 0
            for i in sample:
                sys, usr = builder(q2s[i], q1s[i], answers[str(i)])
                try:
                    verdict = parse(call(model, [{"role": "system", "content": sys},
                                                 {"role": "user", "content": usr}]))
                except Exception:
                    continue  # skip rather than count as NO
                used += 1
                if verdict == dups[i]:
                    correct += 1
                if dups[i] and verdict:
                    reuse_dup += 1
                if not dups[i] and not verdict:
                    block_nd += 1
                time.sleep(0.8)
            acc = correct / used if used else 0
            results.append((f"{model.split('-')[0]}-{model.split('-')[1]}/{pname}",
                            acc, reuse_dup / PER_LABEL, block_nd / PER_LABEL, used))
            print(f"  {model}/{pname}: acc={acc:.2f} reuse={reuse_dup}/{PER_LABEL} "
                  f"block={block_nd}/{PER_LABEL} (n={used})", flush=True)

    results.sort(key=lambda x: x[1], reverse=True)
    print("\n=== JUDGE CONFIG LEADERBOARD ===")
    print(f"{'config':28s} {'acc':>5s} {'reuse':>6s} {'block':>6s}")
    for name, acc, reuse, block, used in results:
        print(f"{name:28s} {acc:>5.0%} {reuse:>6.0%} {block:>6.0%}")
    print(f"\nBEST: {results[0][0]} @ {results[0][1]:.0%}  (target >= 80%)")


if __name__ == "__main__":
    main()
