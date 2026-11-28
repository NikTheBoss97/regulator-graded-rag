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

## References

- Rodrigo Nogueira and Kyunghyun Cho, [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (arXiv, 2019).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
