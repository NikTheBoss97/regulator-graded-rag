<!-- Author: Nicola Antonello -->

# ADR-0025: Rerankers judged by precision@10

- Status: accepted
- Date: 2026-12-01
- Supersedes: for a reranker, the main number of
  [ADR-0012](0012-main-numbers-and-run-records.md), section recall@10, which
  [ADR-0024](0024-paired-comparisons-cross-validated-tuning-and-adoption.md)'s
  comparison and adoption rule are on

## Context

ADR-0012 fixed one main number for retrieval, section recall@10, before any result, so
that no number could be picked after seeing which one looked best, and ADR-0024 runs the
paired test and the adoption rule on it. Experiments E6 to E8 reranked BM25's top 50
passages with three cross-encoders; their predictions were committed on recall@10, and
they ran on 2026-11-28.

After seeing their results, the owner decided on 2026-12-01 that the reranking step is
judged on precision rather than recall. A first stage's job is to bring the cited
sections among the candidates, which recall measures. A reranker only reorders those
candidates, and its job is to put the relevant passages first, so that what the
generator reads is relevant. The owner first chose MRR, then, the same day, precision at
k, as a Stanford lecture judged rerankers, with k = 10, the number of passages the
generator is expected to read.

## Options

| Number for a reranker | Why chosen or not |
|---|---|
| **Precision@10: the share of the top 10 passages whose section the regulator cited** | Chosen by the owner. It measures how much of what the generator would read is relevant. Its weakness here: the labels are sections, not passages, so every passage of a cited section counts as relevant, which is generous for a large section; for a question citing the §172.101 table, ten wrong rows of it score 1.0. |
| MRR: 1 / the rank of the first cited section | The owner's first choice the same day. It needs no cut-off and is not inflated by a large section, but counts only the first cited section. |
| Section recall@10, kept | The number E6 to E8's predictions were committed on. It counts each cited section once, so it shows whether the generator would see every cited section, not how much of what it reads is relevant. |
| Cited sections in the top 10, divided by 10 | For each question it is recall@10 times the number of cited sections, divided by 10, so it adds nothing to recall@10. |

## Decision

- **The number.** A reranker is judged by precision@10: for each answerable question, the
  number of its top 10 passages whose section the regulator cited, divided by 10, also
  when fewer than 10 were ranked. ADR-0024's paired randomization test, interval and
  adoption rule apply to it unchanged. A first stage keeps section recall@10.
- **Records.** Every run's scores file gives precision@10 per question and per type, and
  the README's table shows it next to recall@10. The committed runs' scores files were
  rescored to hold it, which changed no other number. `python -m
  regulator_graded_rag.compare A B --metric precision10` writes a comparison record
  whose file name and contents name the metric; a recall@10 record keeps its earlier
  form, so the committed ones still recompute byte for byte.
- **E6 to E8** are judged on precision@10. Each report says that the number was chosen
  after its results, and gives beside it recall@10, on which its prediction was
  committed, and MRR, the owner's first choice, each with its committed comparison.
- **Tuning.** E6 to E8's depths stay as cross-validation chose them on recall@10 before
  this decision. Reordering only the top 10 changes neither recall@10 nor precision@10,
  so a depth of 10 matches BM25 on both. A later reranking experiment commits its
  prediction on precision@10 before it runs and tunes its depth on it; the run command
  gains that choice when such an experiment needs it.

## Consequences

- E6 to E8's verdicts rest on a number chosen after their results, the forking path
  ADR-0012 guards against. Their reports say so and give the verdicts on recall@10 and
  MRR beside them; the held-out run is the check.
- Precision@10 rewards ranking many passages of one cited section. On the committed
  first-stage runs, gte-modernbert's precision@10 is 0.291 against BM25's 0.263, although
  its recall@10 is 0.079 lower. First stages therefore stay on recall@10: a cited section
  missing from the top 10 cannot be quoted, however precise the rest is.
- A question citing one short section gains at most a tenth for each of its passages in
  the top 10, so precision@10 compares two rankings of the same question, not questions
  with each other.
- ADR-0024 puts the chance of a false adoption over phase 3's eight decisions at about
  18%; choosing among numbers after the results raises it by an amount not measured.
