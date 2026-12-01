<!-- Author: Nicola Antonello -->

# 0006: BM25 reranked by ms-marco-MiniLM-L6-v2

- Experiment: E6 of phase 3
- Baseline: `2026-11-24-bm25-dev-1`, BM25 with k1 1.2 and b 0.75, still the baseline
  after E1 to E5, none of which was adopted
- The one change: BM25's top 50 passages are reranked by the cross-encoder
  ms-marco-MiniLM-L6-v2, which reorders the top d of them, with d chosen by 5-fold
  cross-validation on dev from 10, 20, 30 and 50 (ADR-0024); ranks below d keep BM25's
  order
- Configurations tried in phase 3 so far: 6, a cross-validated method counting as one
- Judged on: precision@10, which the owner chose for rerankers on 2026-12-01, after these
  results ([ADR-0025](../adr/0025-rerankers-judged-by-precision-at-10.md)); the
  prediction below was committed on section recall@10

## 1. Question and hypothesis

Written on 2026-11-28, before the runs of E6, E7 and E8, and committed with this config
before them, so the run's commit shows the prediction came first.

**Question.** Does reranking BM25's top 50 passages with ms-marco-MiniLM-L6-v2 raise
section recall@10 over BM25 alone on the dev split's answerable letter questions?

**Hypothesis.** It does not. The model is small, 23M parameters, and was trained on
MS MARCO's web search queries, far from the regulation's language, and reranking a
strong keyword baseline has often failed to help.

**Prediction.** The paired test does not support a gain over BM25: p is 0.05 or more,
or the mean difference is 0 or below. The hypothesis is refuted if E6 beats BM25 with
p < 0.05 and a positive mean difference.

## 2. Related work

- **The cross-encoder design.** Nogueira and Cho scored each question and passage pair
  with BERT and reranked a first stage's candidates, topping the MS MARCO passage task
  by 27% relative MRR@10 (Nogueira and Cho, 2019, *read-part*). This stage follows that
  design; MiniLM's model card says it was trained on the same MS MARCO passage task.
- **Reranking a strong baseline rarely helps significantly.** Of five recent neural
  models that reranked strong TREC Robust04 baselines, one improved them significantly
  (Yang et al., 2019, *read-part*).

*read-part*: the abstract was read, not the whole paper.

## 3. Setup

- **Stages:** BM25 with k1 1.2 and b 0.75, the baseline's, keeps its top 50 passages per
  question. ms-marco-MiniLM-L6-v2, at revision `233902d…` and in float32, its stored
  precision, then scores each of them read together with the question, the pair cut to
  512 tokens, as the model's raw logit.
- **Reranking:** the top d passages are put in the order of the reranker's scores, ties
  keeping BM25's order, and the passages below d keep BM25's order. Reordering the top 10
  changes neither which sections nor which passages are in it, so d = 10 gives BM25's
  section recall@10 and precision@10 exactly.
- **Tuning:** d is chosen from 10, 20, 30 and 50 by 5-fold cross-validation on dev's
  section recall@10, with E4's folds and rule (ADR-0024), before the owner chose
  precision@10. Folds 0, 2, 3 and 4 chose d = 10, fold 1 chose d = 30, and all of dev
  chose d = 10.
- **Config:** `eval/configs/rerank-minilm-bm25.toml`, run through the pipeline of
  [ADR-0023](../adr/0023-experiments-as-configs-run-by-one-cached-pipeline.md).
- **Runs:** the baseline `2026-11-24-bm25-dev-1` ran at commit `5cf37c3` (tree
  `68e22c96`); this experiment's `2026-11-28-rerank-minilm-bm25-dev-1` ran at commit
  `c33f1f7` (tree `f2e60ae4`), with no uncommitted changes to tracked files, first of the
  three rerankers. That commit holds this report's question, hypothesis and related
  work, and the config. Both runs used corpus version `ecaac596…` and gold set
  `7bfdfdf9…`: 250 dev items, 214 of them answerable and scored. Their scores files were
  rescored on 2026-12-01 to add precision@10, which changed no other number.
- **Decision:** the paired randomization test of ADR-0024 on per-question precision@10,
  the number the owner chose for rerankers after these results (ADR-0025), with 100,000
  sign flips from the seed `phase-3-paired-2026-11-25` and a 95% t-interval for the mean
  difference. Section recall@10, on which the prediction was committed, and MRR, the
  owner's first choice, are tested the same way and reported beside it.
- **Machine and cost:** the Windows laptop with an RTX 4070 Laptop GPU (8 GB), Python
  3.14.7, torch 2.14.1 with CUDA 12.6, idle. Everything ran locally, at no cost; the run
  took 45 seconds.

## 4. Results

| Questions | n | Run | P@10 | R@5 | R@10 | R@20 | R@50 | MRR | nDCG@10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| all | 214 | BM25 | 0.263 | 0.610 | 0.691 | 0.761 | 0.856 | 0.575 | 0.558 |
|  |  | MiniLM reranker | 0.257 | 0.583 | 0.672 | 0.752 | 0.856 | 0.566 | 0.549 |
| lookup | 122 | BM25 | 0.222 | 0.639 | 0.721 | 0.779 | 0.869 | 0.514 | 0.559 |
|  |  | MiniLM reranker | 0.217 | 0.607 | 0.705 | 0.779 | 0.869 | 0.511 | 0.551 |
| multi_passage | 49 | BM25 | 0.239 | 0.452 | 0.547 | 0.649 | 0.793 | 0.570 | 0.454 |
|  |  | MiniLM reranker | 0.231 | 0.420 | 0.526 | 0.618 | 0.793 | 0.515 | 0.431 |
| table | 43 | BM25 | 0.407 | 0.707 | 0.770 | 0.838 | 0.893 | 0.754 | 0.675 |
|  |  | MiniLM reranker | 0.398 | 0.704 | 0.747 | 0.827 | 0.893 | 0.780 | 0.675 |

The differences, the MiniLM reranker minus BM25, with 95% intervals:

| Questions | n | Precision@10 | Section recall@10 | MRR |
|---|---:|---|---|---|
| all | 214 | −0.007 [−0.016, +0.002] | −0.019 [−0.045, +0.008] | −0.009 [−0.054, +0.036] |
| lookup | 122 | −0.005 [−0.018, +0.008] | −0.016 [−0.056, +0.023] | −0.003 [−0.060, +0.054] |
| multi_passage | 49 | −0.008 [−0.022, +0.006] | −0.020 [−0.071, +0.030] | −0.055 [−0.142, +0.032] |
| table | 43 | −0.009 [−0.029, +0.011] | −0.023 [−0.070, +0.024] | +0.026 [−0.101, +0.153] |
| p, all questions |  | 0.19 | 0.23 | 0.69 |

- **On precision@10, the paired randomization test gives p = 0.19.** The reranker's
  precision@10 is 0.007 below BM25's, inside the noise. The results by type are
  description, not tests.
- **On section recall@10, the number the prediction was committed on, p = 0.23,** and
  on MRR p = 0.69: no number shows a difference.
- **All of the difference in precision@10 and recall@10 comes from fold 1,** the one fold
  that chose d = 30: the other folds' d = 10 leaves both numbers as BM25's on every
  question, and every flip of either number is fold 1's.
- The spread of the per-question differences in precision@10 is 0.067, so the smallest
  difference this sample detects at power 0.8 is 0.013; in recall@10, 0.199 and 0.038.
- **Each depth, fixed for every question,** from the run record's recall@10 scores: d = 10
  gives BM25's 0.691 exactly, and every deeper reranking lowers it, to 0.651 at d = 20
  (p = 0.044), 0.673 at d = 30 (p = 0.44) and 0.642 at d = 50 (p = 0.049). The record
  keeps each depth's recall@10 only, so the same table on precision@10 is not published.
  These tests are description; cross-validation made the choice.
- **Latency per question:** median 0.165 s and 95th percentile 0.282 s for BM25 and the
  reranker together, against 0.050 s and 0.112 s for BM25 alone.

## 5. Flips

On recall@10, 4 questions improved and 9 regressed; on precision@10, 10 improved and 15
regressed, since any passage entering or leaving the top 10 changes it. All of them are
in fold 1, at d = 30, and the comparison records list them. The flips below are
recall@10's, where a cited section enters or leaves the top 10. The last three columns
use report 0001's rule: each question is sorted by its first match, a section number of
Parts 171 to 180 (`\b1(?:7[1-9]|80)\.\d+`), then a UN or NA identification number
(`\b(?:UN|NA)\s?\d{4}\b`), else neither.

| Questions | All | lookup | multi_passage | table | A section number in the question | A UN or NA number | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|
| Improved | 4 | 2 | 2 | 0 | 3 | 0 | 1 |
| Regressed | 9 | 4 | 4 | 1 | 4 | 0 | 5 |
| All answerable | 214 | 122 | 49 | 43 | 130 | 16 | 68 |

The ranks below are each cited section's first passage, in BM25's list and then in the
reranked one, from the run records.

- **The regressions push a cited section from BM25's top 10 to below it,** most often
  from its top 3: §173.315 from 3rd to 29th (19-0047-Q3), §178.504 from 3rd to 21st
  (18-0008-Q1), §171.25 from 3rd to 20th (23-0081-Q1), §173.134 from 1st to 13th
  (20-0062-Q1) and §177.834 from 2nd to 12th (24-0120-Q2).
- **The improvements lift a section BM25 ranked 14th to 26th** into the top 10:
  §172.407 from 26th to 3rd (25-0055-Q1), §172.203 from 19th to 2nd (25-0090-Q3),
  §173.307 from 14th to 8th (25-0133-Q1) and §173.134 from 14th to 10th (20-0064-Q2).

## 6. Threats to validity

- **The deciding number was chosen after the results** (ADR-0025). Section recall@10, on
  which the prediction was committed, and MRR give the same verdict.
- **One fold decides the run.** The run differs from BM25's precision@10 and recall@10
  only on fold 1's questions, so another seed could have dealt folds that all chose
  d = 10 and matched BM25 exactly; the verdict would not change.
- **One first stage.** The reranker reorders BM25's top 50, so its recall@10 cannot pass
  BM25's recall@50, 0.856.
- **Questions from one letter are not independent.** Flipping all of a letter's
  questions together, with ADR-0024's test over each letter's summed differences in
  precision@10 (`compare.letter_sums`), gives p = 0.19: the result holds. This
  check is reported beside the decision, not as part of it.
- **The questions are written by professionals,** and **the labels are the regulator's
  citations,** as in reports 0001 to 0005.
- **Latency was measured on a GPU.** The demo will run on a CPU, where the reranker was
  not timed.
- **Dev split only.** Cross-validation chose each question's depth without that
  question, so its score is not inflated by the choice, but the held-out split has not
  been run.

## 7. Verdict

**Inconclusive.** The MiniLM reranker lowers precision@10, the number the owner chose for
rerankers after these results, by 0.007 (95% interval −0.016 to +0.002, p = 0.19), so by
ADR-0024 the simpler, cheaper setup stays: BM25 remains the baseline. The hypothesis,
committed on section recall@10, held: recall@10 falls by 0.019 (p = 0.23), a difference
the test does not support. Configurations tried in phase 3 so far: 6.

## 8. Reproduction

From the repository root, with the Compose database up and the passage index built as
in report 0001's reproduction; the first run needs `--download` to fetch the pinned
weights.

```
uv run --group models --env-file .env python -m regulator_graded_rag.run --split dev --config eval/configs/rerank-minilm-bm25.toml
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-minilm-bm25-dev-1 --metric precision10
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-minilm-bm25-dev-1
uv run python -m regulator_graded_rag.compare 2026-11-24-bm25-dev-1 2026-11-28-rerank-minilm-bm25-dev-1 --metric mrr
```

A rerun writes a new run folder and deals the same folds from the same seed. The
comparison records recompute byte for byte from the two committed runs, which a unit test
checks.

## References

- Rodrigo Nogueira and Kyunghyun Cho, [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (arXiv, 2019).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
