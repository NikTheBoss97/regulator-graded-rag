<!-- Author: Nicola Antonello -->

# 0007: BM25 reranked by bge-reranker-v2-m3

- Experiment: E7 of phase 3
- Baseline: `2026-11-24-bm25-dev-1`, BM25 with k1 1.2 and b 0.75, still the baseline
  after E1 to E5, none of which was adopted; E6 and E8 run beside this experiment, and
  each is compared with BM25
- The one change: BM25's top 50 passages are reranked by the cross-encoder
  bge-reranker-v2-m3, which reorders the top d of them, with d chosen by 5-fold
  cross-validation on dev from 10, 20, 30 and 50 (ADR-0024); ranks below d keep BM25's
  order
- Configurations tried in phase 3 so far: 7, a cross-validated method counting as one
- Judged on: precision@10, which the owner chose for rerankers on 2026-12-01, after these
  results ([ADR-0025](../adr/0025-rerankers-judged-by-precision-at-10.md)); the
  prediction below was committed on section recall@10
- Added on 2026-12-08: by the design's rule each experiment is compared with the last one
  adopted, so E8 is judged against this one as well as BM25; the owner confirmed that
  reading after the results

## 1. Question and hypothesis

Written on 2026-11-28, before the runs of E6, E7 and E8, and committed with this config
before them, so the run's commit shows the prediction came first.

**Question.** Does reranking BM25's top 50 passages with bge-reranker-v2-m3 raise
section recall@10 over BM25 alone on the dev split's answerable letter questions?

**Hypothesis.** It does not, by a margin this sample can detect. The model is large,
568M parameters, but in its own builders' comparison of rerankers on English retrieval
it scored below the first stage it reranked, and reranking a strong keyword baseline has
often failed to help.

**Prediction.** The paired test does not support a gain over BM25: p is 0.05 or more,
or the mean difference is 0 or below. The hypothesis is refuted if E7 beats BM25 with
p < 0.05 and a positive mean difference.

## 2. Related work

- **This model below its first stage.** Reranking Qwen3-Embedding-0.6B's top 100 on
  the English retrieval tasks of MTEB, bge-reranker-v2-m3 scored 57.03, below the
  embedding model's own 61.82, while Qwen3-Reranker-0.6B scored 65.80 (Zhang et al.,
  2025, Table 4, *read-part*).
- **Reranking a strong baseline rarely helps significantly.** Of five recent neural
  models that reranked strong TREC Robust04 baselines, one improved them significantly
  (Yang et al., 2019, *read-part*).

*read-part*: the abstract and the sections reporting these results were read, not the
whole paper.

## 3. Setup

- **Stages:** BM25 with k1 1.2 and b 0.75, the baseline's, keeps its top 50 passages per
  question. bge-reranker-v2-m3, at revision `953dc6f…` and in float32, its stored
  precision, then scores each of them read together with the question, as the model's
  raw logit. Its configuration applies a sigmoid by default, which in float32 rounds
  every logit above about 17 to exactly 1.0 and would tie the passages it is surest of,
  so the scorer asks for the logit, which ranks them the same way otherwise. On dev its
  highest logit was 8.19, so the sigmoid would not have tied any passage here.
- **Reranking:** the top d passages are put in the order of the reranker's scores, ties
  keeping BM25's order, and the passages below d keep BM25's order. Reordering the top 10
  changes neither which sections nor which passages are in it, so d = 10 gives BM25's
  section recall@10 and precision@10 exactly.
- **Tuning:** d is chosen from 10, 20, 30 and 50 by 5-fold cross-validation on dev's
  section recall@10, with E4's folds and rule (ADR-0024), before the owner chose
  precision@10. Every fold chose d = 50, and so did all of dev.
- **Config:** `eval/configs/rerank-bge-m3-bm25.toml`, run through the pipeline of
  [ADR-0023](../adr/0023-experiments-as-configs-run-by-one-cached-pipeline.md).
- **Runs:** the baseline `2026-11-24-bm25-dev-1` ran at commit `5cf37c3` (tree
  `68e22c96`); this experiment's `2026-11-28-rerank-bge-m3-bm25-dev-1` ran at commit
  `c33f1f7` (tree `f2e60ae4`), with no uncommitted changes to tracked files, right after
  E6's. That commit holds this report's question, hypothesis and related work, and the
  config. Both runs used corpus version `ecaac596…` and gold set `7bfdfdf9…`: 250 dev
  items, 214 of them answerable and scored. Their scores files were rescored on
  2026-12-01 to add precision@10, which changed no other number.
- **Decision:** the paired randomization test of ADR-0024 on per-question precision@10,
  the number the owner chose for rerankers after these results (ADR-0025), with 100,000
  sign flips from the seed `phase-3-paired-2026-11-25` and a 95% t-interval for the mean
  difference. Section recall@10, on which the prediction was committed, and MRR, the
  owner's first choice, are tested the same way and reported beside it.
- **Machine and cost:** the Windows laptop with an RTX 4070 Laptop GPU (8 GB), Python
  3.14.7, torch 2.14.1 with CUDA 12.6, idle. Everything ran locally, at no cost; the run
  took 12 minutes.

## 4. Results

| Questions | n | Run | P@10 | R@5 | R@10 | R@20 | R@50 | MRR | nDCG@10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| all | 214 | BM25 | 0.263 | 0.610 | 0.691 | 0.761 | 0.856 | 0.575 | 0.558 |
|  |  | bge reranker | 0.331 | 0.689 | 0.743 | 0.806 | 0.856 | 0.671 | 0.642 |
| lookup | 122 | BM25 | 0.222 | 0.639 | 0.721 | 0.779 | 0.869 | 0.514 | 0.559 |
|  |  | bge reranker | 0.304 | 0.738 | 0.795 | 0.836 | 0.869 | 0.630 | 0.667 |
| multi_passage | 49 | BM25 | 0.239 | 0.452 | 0.547 | 0.649 | 0.793 | 0.570 | 0.454 |
|  |  | bge reranker | 0.292 | 0.553 | 0.601 | 0.686 | 0.793 | 0.671 | 0.533 |
| table | 43 | BM25 | 0.407 | 0.707 | 0.770 | 0.838 | 0.893 | 0.754 | 0.675 |
|  |  | bge reranker | 0.453 | 0.703 | 0.758 | 0.858 | 0.893 | 0.789 | 0.696 |

The differences, the bge reranker minus BM25, with 95% intervals:

| Questions | n | Precision@10 | Section recall@10 | MRR |
|---|---:|---|---|---|
| all | 214 | +0.068 [+0.044, +0.092] | +0.052 [+0.007, +0.098] | +0.096 [+0.050, +0.142] |
| lookup | 122 | +0.082 [+0.052, +0.112] | +0.074 [+0.008, +0.140] | +0.116 [+0.054, +0.178] |
| multi_passage | 49 | +0.053 [+0.009, +0.097] | +0.054 [−0.035, +0.144] | +0.101 [−0.008, +0.209] |
| table | 43 | +0.047 [−0.024, +0.117] | −0.012 [−0.093, +0.070] | +0.035 [−0.052, +0.122] |
| p, all questions |  | 0.00001 | 0.026 | 0.00007 |

- **On precision@10, the paired randomization test gives p = 0.00001,** the smallest p
  its 100,000 draws can give. The reranker raises the share of the top 10's passages that
  come from a cited section by 0.068, from 0.263 to 0.331: about two thirds of a passage
  more per question. The results by type are description, not tests.
- **On section recall@10, the number the prediction was committed on, p = 0.026:** the
  reranker brings 0.052 more of the cited sections into the top 10. On MRR, p = 0.00007.
- The spread of the per-question differences in precision@10 is 0.178, so the smallest
  difference this sample detects at power 0.8 is 0.034; in recall@10, 0.337 and 0.065.
- **Each depth, fixed for every question,** from the run record's recall@10 scores:
  0.691 at d = 10, BM25's, 0.705 at d = 20 (p = 0.44), 0.723 at d = 30 (p = 0.14) and
  0.743 at d = 50 (p = 0.026). The deeper the reranker reaches into BM25's list, the more
  cited sections it finds. The record keeps each depth's recall@10 only, so the same
  table on precision@10 is not published. These tests are description; cross-validation
  made the choice.
- **Latency per question:** median 2.967 s and 95th percentile 4.305 s for BM25 and the
  reranker together, against 0.050 s and 0.112 s for BM25 alone. The first 25 questions
  took a median of 2.0 s and the rest 3.0 s, likely a GPU still cool after E6's
  one-minute run.

## 5. Flips

On recall@10, 27 questions improved and 14 regressed; on precision@10, 95 improved and 31
regressed, since any passage entering or leaving the top 10 changes it. The comparison
records list them. The flips below are recall@10's, where a cited section enters or
leaves the top 10. The last three columns use report 0001's rule: each question is
sorted by its first match, a section number of Parts 171 to 180
(`\b1(?:7[1-9]|80)\.\d+`), then a UN or NA identification number
(`\b(?:UN|NA)\s?\d{4}\b`), else neither.

| Questions | All | lookup | multi_passage | table | A section number in the question | A UN or NA number | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|
| Improved | 27 | 13 | 11 | 3 | 15 | 2 | 10 |
| Regressed | 14 | 4 | 7 | 3 | 5 | 1 | 8 |
| All answerable | 214 | 122 | 49 | 43 | 130 | 16 | 68 |

The ranks below are each cited section's first passage, in BM25's list and then in the
reranked one, from the run records.

- **The improvements reach deep into BM25's list.** In 14 of the 27, a cited section
  BM25 ranked below 20th enters the top 10: §172.704 from 47th to 4th (17-0100-Q1), §173.5
  from 36th to 1st (19-0082-Q1), §172.201 from 39th to 2nd (19-0103-Q1), §173.63 from 39th
  to 5th (24-0047-Q1) and §171.1 from 28th to 1st (22-0038-Q2). The other 13 lift a
  section from 11th to 19th.
- **Three regressions push §171.8, the definitions section, far down:** from 2nd to 31st
  (18-0027-Q2), 7th to 36th (18-0081-Q3) and 9th to 35th (26-0027-Q1). Others lose a
  section BM25 ranked first: §173.171 falls to 17th (18-0001-Q3) and §178.345 to 18th
  (25-0043-Q2). Of the 25 questions citing §171.8, it is in the top 10 for 10 with BM25
  and 11 with the reranker.

## 6. Threats to validity

- **The deciding number was chosen after the results** (ADR-0025). Section recall@10, on
  which the prediction was committed, and MRR give the same verdict.
- **Precision@10 counts every passage of a cited section.** On table questions it rises
  by 0.047 while recall@10 falls by 0.012: rows of a cited table entering the top 10
  count as relevant whether or not they are the rows the question needs.
- **Configurations tried.** Seven so far in phase 3. The p on precision@10, 0.00001, and
  on MRR, 0.00007, would pass a Bonferroni correction for seven (0.05 / 7 = 0.0071); the
  p on recall@10, 0.026, would not.
- **The depth was tuned on recall@10,** before the number changed. Whether d = 50 also
  gives the highest precision@10 is not recorded.
- **One first stage.** The reranker reorders BM25's top 50, so its recall@10 cannot pass
  BM25's recall@50, 0.856.
- **Questions from one letter are not independent.** Flipping all of a letter's
  questions together, with ADR-0024's test over each letter's summed differences in
  precision@10 (`compare.letter_sums`), gives p = 0.00001: the result holds. This
  check is reported beside the decision, not as part of it.
- **The questions are written by professionals,** and **the labels are the regulator's
  citations,** as in reports 0001 to 0006.
- **Latency was measured on a GPU,** whose first minutes ran faster. The demo will run on
  a CPU, where the reranker was not timed.
- **Dev split only.** Cross-validation chose each question's depth without that
  question, so its score is not inflated by the choice, but the held-out split has not
  been run.

## 7. Verdict

**Adopted.** bge-reranker-v2-m3 raises precision@10, the number the owner chose for
rerankers after these results, by 0.068 (95% interval +0.044 to +0.092, p = 0.00001), so
by ADR-0024 it is adopted: BM25's top 50 reranked by bge-reranker-v2-m3 at d = 50, the
depth chosen on all of dev, becomes the baseline E8 is compared with. The hypothesis,
committed on section recall@10, was refuted: recall@10 rises by 0.052 (p = 0.026), a gain
the prediction said this sample would not detect. The reranker costs a GPU and about 2.9
s more per question. Configurations tried in phase 3 so far: 7.

## 8. Reproduction

From the repository root, with the Compose database up and the passage index built as
in report 0001's reproduction; the first run needs `--download` to fetch the pinned
weights.

```
uv run --group models --env-file .env python -m regulator_graded_rag.run --split dev --config eval/configs/rerank-bge-m3-bm25.toml
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-bge-m3-bm25-dev-1 --metric precision10
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-bge-m3-bm25-dev-1
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-bge-m3-bm25-dev-1 --metric mrr
```

A rerun writes a new run folder and deals the same folds from the same seed. The
comparison records recompute byte for byte from the two committed runs, which a unit test
checks.

## References

- Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang and Jingren Zhou, [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176) (arXiv, 2025).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
