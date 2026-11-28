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

## References

- Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang and Jingren Zhou, [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176) (arXiv, 2025).
- Wei Yang, Kuang Lu, Peilin Yang and Jimmy Lin, [Critically Examining the "Neural Hype": Weak Baselines and the Additivity of Effectiveness Gains from Neural Ranking Models](https://doi.org/10.1145/3331184.3331340) (SIGIR, 2019).
