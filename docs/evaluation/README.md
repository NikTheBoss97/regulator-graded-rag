<!-- Author: Nicola Antonello -->

# Experiments

Each retrieval or generation change is an experiment against a named baseline on the dev
split. Its report is written while it runs and kept when it loses. A report gives:

- the question and the hypothesis;
- related work;
- the setup;
- results overall, decided by the paired test of
  [ADR-0024](../adr/0024-paired-comparisons-cross-validated-tuning-and-adoption.md) on
  the stage's main number, section recall@10 for a first stage and precision@10 for a
  reranker ([ADR-0025](../adr/0025-rerankers-judged-by-precision-at-10.md)), and by
  question type as description;
- the questions that improved and regressed;
- threats to validity;
- the verdict;
- the commands that reproduce it.

Every number comes from a committed run record in `eval/runs/` or comparison record in
`eval/comparisons/`.

| # | Experiment | Baseline | Verdict | Configurations so far |
|---|---|---|---|---|
| [0001](0001-dense-bge-base-against-bm25.md) | Dense retrieval with bge-base-en-v1.5 | BM25, `2026-11-24-bm25-dev-1` | Rejected: section recall@10 −0.073 (95% interval −0.125 to −0.021), p = 0.0062 | 1 |
| [0002](0002-dense-gte-modernbert-against-bm25.md) | Dense retrieval with gte-modernbert-base | BM25, `2026-11-24-bm25-dev-1` | Rejected: section recall@10 −0.079 (95% interval −0.138 to −0.021), p = 0.0083 | 2 |
| [0003](0003-dense-qwen3-embedding-against-bm25.md) | Dense retrieval with Qwen3-Embedding-0.6B | BM25, `2026-11-24-bm25-dev-1` | Rejected: section recall@10 −0.065 (95% interval −0.117 to −0.014), p = 0.013 | 3 |
| [0004](0004-hybrid-rrf-qwen3-embedding-against-bm25.md) | Hybrid: BM25 and Qwen3-Embedding fused by RRF, k by cross-validation | BM25, `2026-11-24-bm25-dev-1` | Inconclusive: section recall@10 +0.006 (95% interval −0.031 to +0.043), p = 0.74 | 4 |
| [0005](0005-hybrid-weighted-qwen3-embedding-against-bm25.md) | Hybrid: BM25 and Qwen3-Embedding fused by a weighted sum, α by cross-validation | BM25, `2026-11-24-bm25-dev-1` | Inconclusive: section recall@10 +0.011 (95% interval −0.007 to +0.029), p = 0.23 | 5 |
| [0006](0006-rerank-minilm-bm25-against-bm25.md) | Rerank BM25's top 50 with ms-marco-MiniLM-L6-v2, depth by cross-validation | BM25, `2026-11-24-bm25-dev-1` | Inconclusive: precision@10 −0.007 (95% interval −0.016 to +0.002), p = 0.19; judged on precision@10, chosen after the results | 6 |
| [0007](0007-rerank-bge-m3-bm25-against-bm25.md) | Rerank BM25's top 50 with bge-reranker-v2-m3, depth by cross-validation | BM25, `2026-11-24-bm25-dev-1` | Adopted: precision@10 +0.068 (95% interval +0.044 to +0.092), p = 0.00001; judged on precision@10, chosen after the results | 7 |
| [0008](0008-rerank-qwen3-bm25-against-bm25.md) | Rerank BM25's top 50 with Qwen3-Reranker-0.6B, depth by cross-validation | E7, `2026-11-28-rerank-bge-m3-bm25-dev-1`, adopted and earlier in the design's order; BM25 beside it | Inconclusive against E7: precision@10 +0.011 (95% interval −0.009 to +0.031), p = 0.31; against BM25 +0.079, p = 0.00001; judged on precision@10 against E7, both chosen after the results | 8 |
