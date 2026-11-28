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

## References

- Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang and Jingren Zhou, [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176) (arXiv, 2025).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
