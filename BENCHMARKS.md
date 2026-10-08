# cacheguard benchmarks

Measured 2026-10-08 on one Windows laptop. Raw outputs: `benchmarks/raw/`. Scripts: `benchmarks/`.
Data: first 5,000 pairs of Quora Question Pairs (38.2% duplicates), human labels. Confidence intervals are 95% bootstrap, 1,000 resamples (seed 0).

| Metric | Value | Baseline | n | Command | Reproduced? |
|---|---|---|---|---|---|
| Tests / coverage | 45 pass, 89% line coverage | n/a | 45 | `pytest --cov=cacheguard` | yes |
| False-hit rate @ 0.75 (MiniLM, projected to 70% duplicate traffic) | 12.5% [11.9, 13.1] | n/a | 5,000 pairs | `python benchmarks/run_curve.py` | yes |
| False-hit rate @ 0.80 | 10.5% [9.9, 11.2] | n/a | 5,000 | same | yes (README labels this "@ 0.85", see note 1) |
| False-hit rate @ 0.85 | 8.7% [7.9, 9.4] | n/a | 5,000 | same | partly: README says ~9-10% |
| False-hit rate @ 0.90 | 6.4% [5.6, 7.2] | n/a | 5,000 | same | yes |
| False-hit rate @ 0.93 | 4.7% [3.9, 5.6] | n/a | 5,000 | same | yes |
| Same rates, raw QQP (38% duplicates, worst case) | 35.1% @ 0.75, 30.8% @ 0.80, 26.4% @ 0.85, 20.4% @ 0.90, 15.6% @ 0.93 | n/a | 5,000 | same | yes |
| Embedding models at equal 30% hit rate (wrong-answer rate) | mpnet 7.1% [6.4, 7.8], bge-small 7.8% [7.0, 8.5], MiniLM 8.6% [7.7, 9.3], gte-small 8.8% [8.0, 9.6] | MiniLM (popular default) | 5,000 | same | partly, see note 2 |
| mpnet vs MiniLM, relative cut in wrong answers | 17.4% [10.4, 21.8] | MiniLM | 5,000 | same | yes (README: ~17%) |
| End-to-end, judge = gpt-4o-mini: wrong answers vs naive cache @ 0.80 | 644 -> 191 per 5,000 requests: 70.3% fewer [65.4, 74.8] | naive cache @ 0.80 | 150 gray-zone pairs per label | `python benchmarks/run_judge_e2e.py` | no, see note 3 |
| Correct cache hits retained | 68.7% [64.0, 73.5] | naive cache @ 0.80 | same | same | no: README says 87% |
| Judge behavior (gpt-4o-mini) | reuses 47.3% of true duplicates [39.5, 55.3]; blocks 84.7% of look-alikes [78.0, 89.6] | n/a | 150 per label | same | n/a |
| Judge errors | 0 of 300 calls | n/a | 300 | same | n/a |
| Judge call latency (gpt-4o-mini, includes network) | p50 1,071 ms, p95 1,870 ms | README: 356 / 794 ms (Groq) | 300 calls | same | different judge, see note 3 |
| Cacheguard overhead (embedding + lookup, stub LLM and judge) | hit: p50 22 ms, p95 128 ms. gray zone: p50 82 ms, p95 235 ms. miss: p50 36 ms, p95 232 ms | n/a | 500 per path | `python benchmarks/run_latency.py` | n/a |
| Estimated gray-zone request latency | about 1.15 s p50 (82 ms overhead + 1,071 ms judge) | n/a | derived | n/a | sum of two measurements |

## Cost model (a model, not a measurement)

Assumptions, all mine: 1,000,000 requests with the same traffic structure as these 5,000 pairs; an average LLM request is 400 input + 250 output tokens; a judge call is 250 input + 10 output tokens; prices are gpt-4o-mini list prices of $0.15 / $0.60 per million tokens (assumed, not looked up today). Judge rates are the measured 47.3% reuse and 84.7% block.

| | Naive cache @ 0.80 | cacheguard |
|---|---|---|
| Requests served from cache | 418,600 (41.9%) | 237,305 (23.7%) |
| LLM spend avoided | $88 | $50 |
| Judge spend | $0 | $12 (279,200 calls) |
| Net spend avoided | $88 | $38 |
| Wrong answers served | 128,800 | 38,203 |

Under these assumptions cacheguard keeps about 43% of the dollar savings (the 68.7% above counts correct hits, not dollars, because the judge also costs money) and cuts wrong answers by 70.3%. It is a safety layer that costs money, not a cost optimizer. At cheaper LLM prices the judge call becomes a larger share of the savings.

## Notes and caveats

1. **README labelling.** The README says "10.5% @ 0.85" for the false-hit rate. In my data 10.5% is the figure at threshold 0.80; at 0.85 it is 8.7% [7.9, 9.4]. The agreement with AWS's ~9% still holds at 0.85.
2. **Model ranking.** The README ranks gte-small last (9.9%) and puts MiniLM at 8.1%. Here gte-small (8.8%) and MiniLM (8.6%) are statistically indistinguishable (intervals overlap). The README also compares at the nearest grid threshold; I match hit rate exactly using quantiles. mpnet is clearly the safest in both.
3. **The judge result does not match the README, and the judge is different.** The README's 61% fewer wrong answers and 87% retained used Groq `llama-3.3-70b-versatile`; that model returns 404 on this Groq key, so I could not rerun it. A free Groq run (gpt-oss-120b) hit connection errors and was aborted, so there is **no measurement of a free judge**. The numbers above use gpt-4o-mini, which costs money (about a cent per 100 pairs). That judge cuts more wrong answers (70% vs 61%) but retains far fewer correct hits (69% vs 87%), and it would fail the README's own gate of 80% retained. Also, cacheguard's default judge model name is now dead on this key: with the default, every gray-zone call fails and the judge fail-safe blocks everything, which looks safe but saves nothing.
4. **Latency was measured on a busy laptop** (browser, IDE open, low free RAM). p95 values in particular are inflated; the README's 17 ms embedding figure is plausible on an idle machine.
5. The end-to-end result is a projection: rates measured on 150 gray-zone pairs per label are applied to the exact band counts of the 5,000 pairs (high band 109 wrong / 588 right, gray band 861 duplicates / 535 look-alikes). Cached answers for the judge were generated by gpt-4o-mini (the judge never sees ground truth).
6. QQP is question paraphrase data, not customer-support traffic. "70% duplicate" is an assumed prior, not measured.
7. No cacheguard source file was modified.

## Not run

- Free-judge (Groq or local Ollama) end-to-end: aborted on connection errors, see note 3.
- Judge latency for a free judge.
