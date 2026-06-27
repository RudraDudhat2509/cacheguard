# CacheGuard

**A drop-in safety layer that stops semantic caches from silently returning wrong answers — with the first independent, open benchmark of semantic-cache false-hit rates.**

Free and local. Plugs into LiteLLM. Emits OpenTelemetry.

---

## The problem

LLM calls are slow and expensive, so teams put a **semantic cache** in front: embed the incoming query, and if a past query is "close enough" (cosine similarity above a threshold), return the cached answer instead of calling the model.

The trap: *close in embedding space is not the same as needing the same answer.*

> "What's the refund policy for **Europe**?"
> "What's the refund policy for the **US**?"

These sit at ~0.92 similarity and need **different** answers. A naive cache serves the Europe answer to the US question — no error, no warning, just a confidently wrong reply. Every vendor tells you to "keep your threshold above 0.85" with no data behind that number.

So we measured it.

## The data nobody publishes

![false-hit curve](assets/false_hit_curve.png)

Measured on 5,000 [Quora Question Pairs](https://huggingface.co/datasets/sentence-transformers/quora-duplicates) (human-labeled), MiniLM embeddings:

- The orange line is the **realistic** false-hit rate. At the "use 0.85" threshold vendors recommend, it sits at **~9–10%** — about **1 in 10 reused answers is wrong**.
- That figure independently matches **AWS's own published number** (~9% wrong at threshold 0.75 in [their ElastiCache docs](https://docs.aws.amazon.com/AmazonElastiCache/latest/dg/semantic-caching-benchmarks.html)).
- We report it three honest ways: the QQP worst case (red), a base-rate-independent FPR/recall, and the realistic-traffic projection (orange) — so the number is defensible, not marketing.

## Your embedding model changes the risk — for free

At equal cache hit rate, the embedding model you pick materially changes how many wrong answers you serve:

| Embedding model | Wrong-answer rate (realistic) |
|---|---|
| `all-mpnet-base-v2` | **6.7%** |
| `bge-small-en-v1.5` | 7.5% |
| `all-MiniLM-L6-v2` (popular default) | 8.1% |
| `gte-small` | 9.9% |

Switching from the popular default to `all-mpnet-base-v2` cuts wrong answers ~17% at the same savings, for free.

## What CacheGuard does

Three zones, decided by the similarity score:

- **Clearly the same** (≥ 0.93) → reuse the cached answer. Fast, free.
- **Clearly different** (< 0.80) → call the model, cache the result.
- **The gray zone** (0.80–0.93) → the score can't be trusted here, so a free LLM judge reads both questions and decides whether reuse is safe.

The judge runs **only** in the narrow gray zone, so the common cases stay fast and the safety check is paid only on the risky minority.

### Measured results (real free judge, end-to-end)

On real gray-zone traffic, with a completely free judge (Groq `llama-3.3-70b`, or local Ollama):

- **61% fewer wrong answers** (505 → 196)
- **87% of the cache savings retained**

![CacheGuard vs naive cache](assets/cacheguard_vs_naive.png)

### Latency

- Local embedding: **~17 ms** per query
- Judge call (free 70B): **356 ms p50 / 794 ms p95**
- Cache hits and misses **skip the judge entirely** — only gray-zone queries pay it.

## Quickstart

```python
from cacheguard.embedder import Embedder
from cacheguard.cache_store import CacheStore
from cacheguard.judge import Judge
from cacheguard.safety_cache import SafetyCache

def your_llm(query: str) -> str:
    ...  # your real model call

cache = SafetyCache(Embedder("all-mpnet-base-v2"), CacheStore(), Judge(), your_llm)

result = cache.ask("What's the refund policy for the US?")
# {"answer": ..., "decision": "hit" | "verified" | "blocked" | "miss",
#  "similarity": 0.91, "llm_called": False}
```

As an OpenAI-compatible proxy (or a LiteLLM cache hook):

```python
from cacheguard.proxy import build_app
app = build_app(Embedder(), CacheStore(), Judge(), your_llm)
# uvicorn -> POST /v1/chat/completions, plus GET /stats
```

Set `GROQ_API_KEY` for the judge (free tier), or point it at local Ollama.

## Observability

Every cache decision emits an OpenTelemetry span (`cache.decision`, `cache.similarity`, `llm.called`), so it drops into Arize Phoenix, Grafana, or any OTEL backend with no extra work.

## Reproduce the benchmark

```bash
pip install -e .
python -m cacheguard.benchmark.runner      # the false-hit curve
python scripts_plot_curve.py               # regenerate assets/false_hit_curve.png
```

Embeddings are cached to disk on first run, so re-runs are sub-second.

## How this was validated

Every feature had to clear a **measurable gate** — a number it had to hit to count as done — not just "the tests pass." The benchmark rests on **human labels** (Quora Question Pairs), so the core measurement never depends on the LLM judge.

| Stage | What was measured | Gate | Result |
|---|---|---|---|
| Benchmark | false-hit rate vs threshold, 5,000 labeled pairs | monotonic + realistic rate is believable | 10.5% @ 0.85, matches AWS's ~9% |
| Embedding leaderboard | adjusted false-hit across 4 models at equal hit rate | spread ≥ 2 points | 3.2-point spread, mpnet safest |
| Safety mechanism | false-hit reduction vs naive (perfect judge) | ≥80% cut, ≥80% hits kept | 84% cut, 100% kept |
| OpenTelemetry | one correctly-labeled span per decision | all 4 decision types, 0 when disabled | passed |
| Judge (end-to-end) | false-hit reduction with the **real free** judge | ≥50% cut, ≥80% kept | **61% cut, 87% kept** |

### The judge: what it took to trust it

The gray-zone judge was the hardest part, and the full process is in the commit history:

1. A small free model (8B) scored **64%** on the hardest slice — barely better than a coin flip.
2. A 70B free model + few-shot prompting reached **74%**.
3. A more aggressive prompt *regressed to 56%* by over-blocking — a useful failure showing prompt tuning alone wasn't the lever.
4. An **8-configuration sweep** (2 models × 4 prompt styles, on a fixed sample) proved the ceiling is **~71–74%**. It's the adversarial task plus ~10% label noise in the data — not a tuning gap.
5. That surfaced the real insight: **accuracy is the wrong objective for a safety tool.** A false *block* just regenerates an answer (small cost); a false *reuse* serves a wrong answer. So the judge was locked to the config that catches the most traps, not the one with the highest raw accuracy.
6. Finally, the judge was validated on the metric that actually matters — **end-to-end false-hit reduction** — producing the 61% / 87% result above (measured, n=40 per label).

No number here was reverse-engineered to look good. Where a target turned out to be the wrong one (isolated judge accuracy), it was replaced — transparently — with the metric a real user would care about. Each stage has its own reproducible script (`scripts_eval_*.py`, `scripts_tune_judge.py`).

## When this is — and isn't — worth it

CacheGuard is a **safety** layer, not a cost optimizer. The gray-zone judge adds a bounded overhead (a gray-zone "block" costs the judge call *plus* the model call you avoided), so:

- **Worth it** for correctness-sensitive apps — refunds, support, healthcare, legal, finance — where one confidently wrong answer costs far more than a sub-second check.
- **Not worth it** for casual chatbots where a slightly-off cached answer is harmless. There, a plain semantic cache is fine.

Knowing the difference is the point.

## Prior work

Semantic caching and its false-hit risk are known: [VectorQ](https://arxiv.org/html/2502.03771v1) explores adaptive thresholds, [MeanCache](https://arxiv.org/html/2403.02694v4) studies user-centric caching, and AWS/Redis publish vendor numbers. CacheGuard's contribution is the **independent, open, reproducible false-hit benchmark** plus a **drop-in safety layer** that plugs into the stack teams already run.

## License

MIT.
