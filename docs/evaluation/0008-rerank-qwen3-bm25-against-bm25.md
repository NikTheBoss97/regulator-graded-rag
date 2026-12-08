<!-- Author: Nicola Antonello -->

# 0008: BM25 reranked by Qwen3-Reranker-0.6B

- Experiment: E8 of phase 3
- Baseline: `2026-11-24-bm25-dev-1`, BM25 with k1 1.2 and b 0.75, still the baseline
  after E1 to E5, none of which was adopted; E6 and E7 run beside this experiment, and
  each is compared with BM25
- The one change: BM25's top 50 passages are reranked by Qwen3-Reranker-0.6B, through
  its own sentence-transformers files, which score by the logits of "yes" and "no" with
  the model's chat template and the instruction those files store as the default,
  written for web search: "Given a web search query, retrieve relevant passages that
  answer the query". It reorders the top d of them, with d chosen by 5-fold
  cross-validation on dev from 10, 20, 30 and 50 (ADR-0024), and ranks below d keep
  BM25's order
- Configurations tried in phase 3 so far: 8, a cross-validated method counting as one
- Judged on: precision@10, which the owner chose for rerankers on 2026-12-01, after these
  results ([ADR-0025](../adr/0025-rerankers-judged-by-precision-at-10.md)); the
  prediction below was committed on section recall@10. E7 was adopted, so by the design's
  rule E8 is also judged against it, the current baseline. The text committed before the
  runs named BM25 only; the owner confirmed the comparison against E7 on 2026-12-08,
  after the results

## 1. Question and hypothesis

Written on 2026-11-28, before the runs of E6, E7 and E8, and committed with this config
before them, so the run's commit shows the prediction came first.

**Question.** Does reranking BM25's top 50 passages with Qwen3-Reranker-0.6B raise
section recall@10 over BM25 alone on the dev split's answerable letter questions?

**Hypothesis.** It does. Unlike the dense models of E1 to E3, a cross-encoder reads the
question and the passage together, so it can weigh the exact terms the requesters use;
it only reorders BM25's own candidates; and in its builders' comparison this model
raised the first stage it reranked and outscored bge-reranker-v2-m3.

**Prediction.** E8 beats BM25 with p < 0.05 and a positive mean difference in section
recall@10. As description, not a test, its difference against BM25 is above E7's. The
hypothesis is refuted if the paired test does not support a gain: p is 0.05 or more, or
the mean difference is 0 or below.

## 2. Related work

- **This model above its first stage.** Reranking Qwen3-Embedding-0.6B's top 100 on
  the English retrieval tasks of MTEB, Qwen3-Reranker-0.6B scored 65.80 against the
  embedding model's own 61.82 and bge-reranker-v2-m3's 57.03 (Zhang et al., 2025,
  Table 4, *read-part*).
- **Reranking a strong baseline rarely helps significantly.** Of five recent neural
  models that reranked strong TREC Robust04 baselines, one improved them significantly
  (Yang et al., 2019, *read-part*).
- **This corpus.** As a dense retriever, Qwen3-Embedding-0.6B was 0.065 below BM25 in
  section recall@10 (report 0003).

*read-part*: the abstract and the sections reporting these results were read, not the
whole paper.

## 3. Setup

- **Stages:** BM25 with k1 1.2 and b 0.75, the baseline's, keeps its top 50 passages per
  question. Qwen3-Reranker-0.6B, at revision `e61197e…`, then scores each of them read
  together with the question, through its own sentence-transformers files: the score is
  the logit of "yes" minus that of "no" after the model's chat template and stored
  instruction, as the header says. Its weights are stored in bfloat16 and run in
  float32, as the config states.
- **Reranking:** the top d passages are put in the order of the reranker's scores, ties
  keeping BM25's order, and the passages below d keep BM25's order. Reordering the top 10
  changes neither which sections nor which passages are in it, so d = 10 gives BM25's
  section recall@10 and precision@10 exactly.
- **Tuning:** d is chosen from 10, 20, 30 and 50 by 5-fold cross-validation on dev's
  section recall@10, with E4's folds and rule (ADR-0024), before the owner chose
  precision@10. Every fold chose d = 50, and so did all of dev.
- **Config:** `eval/configs/rerank-qwen3-bm25.toml`, run through the pipeline of
  [ADR-0023](../adr/0023-experiments-as-configs-run-by-one-cached-pipeline.md).
- **Runs:** the baseline `2026-11-24-bm25-dev-1` ran at commit `5cf37c3` (tree
  `68e22c96`); E7's `2026-11-28-rerank-bge-m3-bm25-dev-1` and this experiment's
  `2026-11-28-rerank-qwen3-bm25-dev-1` ran at commit `c33f1f7` (tree `f2e60ae4`), with no
  uncommitted changes to tracked files, E8 last of the three. That commit holds this
  report's question, hypothesis and related work, and the config. All three runs used
  corpus version `ecaac596…` and gold set `7bfdfdf9…`: 250 dev items, 214 of them
  answerable and scored. Their scores files were rescored on 2026-12-01 to add
  precision@10, which changed no other number. E8 ran again as
  `2026-12-01-rerank-qwen3-bm25-dev-1`, at commit `e4aee8c` (tree `05e3c107`) with no
  uncommitted changes to tracked files, to time it from a cool start on the idle laptop:
  the code had changed, so every stage computed afresh, and all 250 hit lists, scores
  included, equal the first run's.
- **Decision:** the paired randomization test of ADR-0024 on per-question precision@10,
  the number the owner chose for rerankers after these results (ADR-0025), with 100,000
  sign flips from the seed `phase-3-paired-2026-11-25` and a 95% t-interval for the mean
  difference: against BM25, as the prediction was committed, and against E7, adopted
  before it. Section recall@10, on which the prediction was committed, and MRR, the
  owner's first choice, are tested the same way and reported beside it.
- **Machine and cost:** the Windows laptop with an RTX 4070 Laptop GPU (8 GB), Python
  3.14.7, torch 2.14.1 with CUDA 12.6, idle. Everything ran locally, at no cost; the run
  took 33 minutes and the re-timing 31.

## 4. Results

| Questions | n | Run | P@10 | R@5 | R@10 | R@20 | R@50 | MRR | nDCG@10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| all | 214 | BM25 | 0.263 | 0.610 | 0.691 | 0.761 | 0.856 | 0.575 | 0.558 |
|  |  | bge reranker (E7) | 0.331 | 0.689 | 0.743 | 0.806 | 0.856 | 0.671 | 0.642 |
|  |  | Qwen3 reranker | 0.342 | 0.678 | 0.773 | 0.825 | 0.856 | 0.680 | 0.652 |
| lookup | 122 | BM25 | 0.222 | 0.639 | 0.721 | 0.779 | 0.869 | 0.514 | 0.559 |
|  |  | bge reranker (E7) | 0.304 | 0.738 | 0.795 | 0.836 | 0.869 | 0.630 | 0.667 |
|  |  | Qwen3 reranker | 0.284 | 0.730 | 0.820 | 0.861 | 0.869 | 0.621 | 0.666 |
| multi_passage | 49 | BM25 | 0.239 | 0.452 | 0.547 | 0.649 | 0.793 | 0.570 | 0.454 |
|  |  | bge reranker (E7) | 0.292 | 0.553 | 0.601 | 0.686 | 0.793 | 0.671 | 0.533 |
|  |  | Qwen3 reranker | 0.316 | 0.526 | 0.660 | 0.722 | 0.793 | 0.709 | 0.560 |
| table | 43 | BM25 | 0.407 | 0.707 | 0.770 | 0.838 | 0.893 | 0.754 | 0.675 |
|  |  | bge reranker (E7) | 0.453 | 0.703 | 0.758 | 0.858 | 0.893 | 0.789 | 0.696 |
|  |  | Qwen3 reranker | 0.537 | 0.706 | 0.770 | 0.841 | 0.893 | 0.812 | 0.721 |

The differences, the Qwen3 reranker minus BM25, with 95% intervals:

| Questions | n | Precision@10 | Section recall@10 | MRR |
|---|---:|---|---|---|
| all | 214 | +0.079 [+0.056, +0.102] | +0.082 [+0.037, +0.127] | +0.104 [+0.059, +0.150] |
| lookup | 122 | +0.061 [+0.033, +0.090] | +0.098 [+0.032, +0.165] | +0.107 [+0.046, +0.167] |
| multi_passage | 49 | +0.078 [+0.030, +0.125] | +0.113 [+0.023, +0.204] | +0.138 [+0.025, +0.252] |
| table | 43 | +0.130 [+0.071, +0.190] | +0.000 [−0.056, +0.056] | +0.059 [−0.026, +0.143] |
| p, all questions |  | 0.00001 | 0.00032 | 0.00001 |

The differences, the Qwen3 reranker minus the bge reranker (E7), with 95% intervals:

| Questions | n | Precision@10 | Section recall@10 | MRR |
|---|---:|---|---|---|
| all | 214 | +0.011 [−0.009, +0.031] | +0.030 [−0.004, +0.064] | +0.008 [−0.029, +0.045] |
| lookup | 122 | −0.020 [−0.045, +0.004] | +0.025 [−0.018, +0.067] | −0.009 [−0.055, +0.037] |
| multi_passage | 49 | +0.024 [−0.009, +0.058] | +0.059 [−0.014, +0.132] | +0.038 [−0.071, +0.147] |
| table | 43 | +0.084 [+0.029, +0.139] | +0.012 [−0.077, +0.100] | +0.023 [−0.033, +0.079] |
| p, all questions |  | 0.31 | 0.089 | 0.67 |

- **Against BM25, the paired randomization test on precision@10 gives p = 0.00001,** the
  smallest p its 100,000 draws can give: the reranker raises the share of the top 10's
  passages that come from a cited section by 0.079, from 0.263 to 0.342. On section
  recall@10, the number the prediction was committed on, p = 0.00032, and on MRR
  p = 0.00001.
- **Against E7, adopted before it, the test on precision@10 gives p = 0.31:** the Qwen3
  reranker is 0.011 above the bge reranker, inside the noise, and the tests on recall@10
  (p = 0.089) and MRR (p = 0.67) agree. The results by type are description, not tests.
- **On table questions, precision@10 rises by 0.130 over BM25 while recall@10 does not
  move:** the reranker fills the top 10 with more rows of a cited table, which
  precision@10 counts as relevant whether or not they are the rows the question needs.
  On lookup questions it is the bge reranker that is ahead on precision@10.
- The spread of the per-question differences in precision@10 is 0.168 against BM25 and
  0.148 against E7, so the smallest differences this sample detects at power 0.8 are
  0.032 and 0.029; in recall@10, 0.331 and 0.252, with 0.064 and 0.049.
- **Each depth, fixed for every question,** from the run record's recall@10 scores:
  0.691 at d = 10, BM25's, 0.724 at d = 20 (p = 0.051), 0.759 at d = 30 (p = 0.00052) and
  0.773 at d = 50 (p = 0.00032). The record keeps each depth's recall@10 only, so the
  same table on precision@10 is not published. These tests are description;
  cross-validation made the choice.
- **Latency per question,** from the re-timing: median 5.543 s and 95th percentile
  9.041 s for BM25 and the reranker together, against 2.967 s and 4.305 s with the bge
  reranker and 0.050 s and 0.112 s for BM25 alone. The first run, right after E7's 12
  minutes on the GPU, took 5.996 s and 9.983 s.
- **The same 12 questions took over 20 s in both runs,** up to 88 s. Timed once outside
  the run records, scored alone in a fresh process, they were much faster, and the
  slowest one's time depended on what the process had scored before it: the slow tail
  comes from the run's own state, not from other programs, and why was not
  established.

## 5. Flips

Against BM25, on recall@10, 31 questions improved and 8 regressed; on precision@10, 96
improved and 33 regressed, since any passage entering or leaving the top 10 changes it.
The comparison records list them. The flips below are recall@10's, where a cited section
enters or leaves the top 10. The last three columns use report 0001's rule: each
question is sorted by its first match, a section number of Parts 171 to 180
(`\b1(?:7[1-9]|80)\.\d+`), then a UN or NA identification number
(`\b(?:UN|NA)\s?\d{4}\b`), else neither.

| Questions | All | lookup | multi_passage | table | A section number in the question | A UN or NA number | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|
| Improved | 31 | 15 | 13 | 3 | 21 | 2 | 8 |
| Regressed | 8 | 3 | 4 | 1 | 4 | 1 | 3 |
| All answerable | 214 | 122 | 49 | 43 | 130 | 16 | 68 |

The ranks below are each cited section's first passage, in BM25's list and then in the
reranked one, from the run records.

- **The improvements reach deep into BM25's list.** In 16 of the 31, a cited section
  BM25 ranked below 20th enters the top 10: §172.202 from 41st to 1st and §177.817 from
  33rd to 3rd (24-0120-Q5), §172.400 from 48th to 9th (23-0066-Q2), §171.8 from 37th to
  2nd and §173.25 from 46th to 4th (24-0010-Q1), and §173.5 from 36th to 1st
  (19-0082-Q1). The other 15 lift a section from 11th to 19th.
- **The definitions section rises more often than it falls.** Of the 25 questions citing
  §171.8, it is in the top 10 for 14 with the Qwen3 reranker, against 10 with BM25 and 11
  with the bge reranker: from 31st to 7th (20-0020-Q2) and from 13th to 2nd (21-0098-Q1),
  for instance, though it falls from 9th to 28th in 26-0027-Q1.
- **Three of the eight regressions are the bge reranker's too:** §173.171 falls from 1st
  to 14th (18-0001-Q3), §171.1 from 8th to 19th (24-0011-Q1) and §171.8 from 9th to 28th
  (26-0027-Q1); the MiniLM reranker also loses the last two. Read in full, 18-0001-Q3
  lists four smokeless-powder rows of the §172.101 table before asking whether a
  material keeps its class once it reaches a retailer, and the reranker fills its top
  five with §172.101 rows; nothing in 24-0011-Q1 points to §171.1, the regulations'
  scope, which the regulator cited beside §172.602, still first; and in 26-0027-Q1 the
  §171.8 passage, one definition among many, leaves the top 10, which §172.102's special
  provisions, 7th with BM25, now lead, and which §171.23 and a third §173.115 passage
  enter.

## 6. Threats to validity

- **The deciding number was chosen after the results** (ADR-0025). Section recall@10, on
  which the prediction was committed, and MRR give the same verdicts, against BM25 and
  against E7.
- **So was the baseline.** The text committed before the runs compares E8 with BM25
  only, and against BM25 it would be adopted on every number. The design compares each
  experiment with the last one adopted, and the owner confirmed that reading on
  2026-12-08, after the results; it alone decides that phase 4 retrieves with the bge
  reranker rather than this one.
- **Precision@10 counts every passage of a cited section.** Most of the Qwen3 reranker's
  lead over the bge reranker in precision@10 comes from table questions, +0.084, where
  more rows of a cited table count whether or not they are the rows needed.
- **Configurations tried.** Eight so far in phase 3. The p against BM25 on every number
  would pass a Bonferroni correction for eight (0.05 / 8 = 0.0063).
- **The depth was tuned on recall@10,** before the number changed. Whether d = 50 also
  gives the highest precision@10 is not recorded.
- **The instruction is the model's default for web search,** not one written for the
  regulation; another instruction might score differently.
- **One first stage.** The reranker reorders BM25's top 50, so its recall@10 cannot pass
  BM25's recall@50, 0.856.
- **Questions from one letter are not independent.** Flipping all of a letter's
  questions together, with ADR-0024's test over each letter's summed differences in
  precision@10 (`compare.letter_sums`), gives p = 0.00001 against BM25 and p = 0.37
  against E7: the results hold. This check is reported beside the
  decision, not as part of it.
- **The questions are written by professionals,** and **the labels are the regulator's
  citations,** as in reports 0001 to 0007.
- **Latency depends on the run and the GPU.** The same questions are slow in both runs,
  and the re-timing, started cool, is 0.45 s faster at the median than the first run.
  The demo will run on a CPU, where the reranker was not timed.
- **Dev split only.** Cross-validation chose each question's depth without that
  question, so its score is not inflated by the choice, but the held-out split has not
  been run.

## 7. Verdict

**Inconclusive against E7.** By the design's rule each experiment is judged against the
current baseline, which E7's adoption made BM25 reranked by bge-reranker-v2-m3. Against
it, the Qwen3 reranker raises precision@10, the number the owner chose for rerankers
after these results, by 0.011 (95% interval −0.009 to +0.031, p = 0.31), so by ADR-0024
the simpler, cheaper setup stays: the bge reranker, which takes about half the time per
question. Against BM25, as its prediction was committed, the Qwen3 reranker would be
adopted on every number. The hypothesis held: recall@10 rises by 0.082 over BM25
(p = 0.00032), above E7's 0.052, as the prediction described. Configurations tried in
phase 3 so far: 8.

## 8. Reproduction

From the repository root, with the Compose database up and the passage index built as
in report 0001's reproduction; the first run needs `--download` to fetch the pinned
weights.

```
uv run --group models --env-file .env python -m regulator_graded_rag.run --split dev --config eval/configs/rerank-qwen3-bm25.toml
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-qwen3-bm25-dev-1 --metric precision10
uv run python -m regulator_graded_rag.compare 2026-11-28-rerank-bge-m3-bm25-dev-1 2026-11-28-rerank-qwen3-bm25-dev-1 --metric precision10
```

The same two comparisons without `--metric` give section recall@10, and with
`--metric mrr` MRR. A rerun writes a new run folder and deals the same folds from the
same seed. The comparison records recompute byte for byte from the committed runs, which
a unit test checks.

## References

- Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang and Jingren Zhou, [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176) (arXiv, 2025).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
