<!-- Author: Nicola Antonello -->

# 0015: Generation results

- Phase 4's results: the chosen generator's closed-book, oracle and end-to-end runs on dev,
  the repeat and injection runs, Claude's comparison and the failure analysis by stage
- Section 1 holds the predictions for three research questions, SV, QG and KP, and the
  reason a fourth, MD, has none. It was committed before any generated answer to a dev
  question existed
  ([ADR-0028](../adr/0028-choosing-the-generator-and-the-claude-comparison.md)); the
  results follow the runs

## 1. Questions and predictions

Written on 2026-12-16 and committed before the Claude pilot, the first run to generate an
answer to a dev question, so the commit shows the predictions came first. They were first
drafted on 2026-11-24 from BM25's misses, before phase 3, and are redrafted here from the
misses of the retriever phase 3 adopted, using only committed retrieval runs and the gold
set.

A prediction is refuted when its refutation condition holds, supported when it is not
refuted and all of its conditions hold, and undecided otherwise. Its tests are the
project's: a difference between two runs is tested with
[ADR-0024](../adr/0024-paired-comparisons-cross-validated-tuning-and-adoption.md)'s
two-sided sign-flip test on per-question differences, and a single share gets an exact
Clopper–Pearson interval. Questions from one letter are correlated, so each interval comes
with a bootstrap interval over the 155 letters as a check on clustering, which decides
nothing.

### 1.1 What the committed runs fix

End-to-end, each question gets the top 10 passages of the adopted retriever's committed run,
`2026-11-28-rerank-bge-m3-bm25-dev-1`: BM25's top 50 reranked by bge-reranker-v2-m3 at
depth 50 ([report 0007](0007-rerank-bge-m3-bm25-against-bm25.md)). A question is a miss when
no section PHMSA cited is among those 10. On a miss no quote can come from a cited section,
so every correct verdict on a miss is unsupported.

| Retriever | Misses among the 214 answerable items | lookup (122) | multi_passage (49) | table (43) | Letters | PHMSA's answer on the misses |
|---|---|---|---|---|---|---|
| Adopted (E7) | 36 (16.8%) | 25 | 7 | 4 | 31 | yes 21, no 15 |
| BM25 | 47 (22.0%) | 34 | 11 | 2 | 42 | yes 25, no 22 |

27 of the adopted retriever's 36 misses are also BM25's. PHMSA answered no to 113 of the
214 answerable items (52.8%), which come from 155 letters. The three Claude models share one
stated training cutoff, June 2026 (Anthropic's models page, read on 2026-12-16), and 6
answerable items, from 6 letters, are dated after it.

### 1.2 SV: right verdict, regulator-cited evidence

**Measure.** U = 1 − supported verdict ÷ raw verdict accuracy, on the 214 answerable items,
per model and mode: the share of a model's correct verdicts that lack support. It is
computed from raw verdicts, before the gate turns an answer with no verified quote into a
decline. U = U1 + U2: U1 counts the correct verdicts with no verified quote, and U2 those
whose verified quotes all come from sections PHMSA did not cite.

**Prediction.**

- End-to-end, U is at least 0.12 for every model (the chosen local generator and the three
  Claude models), and at least 0.20 for the local generator.
- In the oracle run, U is at most 0.10 for each Claude model. The local generator's oracle
  U is left to KP: with both bounds on it, the two predictions could hold together only if
  it fell between about 0.06 and 0.10.
- The prediction is refuted if the upper end of any model's end-to-end Clopper–Pearson
  interval falls below 0.07, or if end-to-end and oracle U lie within 5 points of each
  other for every model.

**Where the numbers come from.** With raw verdict accuracy of about 0.8 overall and 0.55 on
the misses, the 36 misses alone give U ≈ 0.55 × 36 ÷ (0.8 × 214) ≈ 0.12, where BM25's 47
gave 0.15. A model whose quotes also fail on one in ten of its other correct verdicts
reaches about 0.20. Both accuracies are assumptions, since no answer had been generated. A
model that answers no on every miss scores 15 of 36 there and gives U ≈ 0.09; one that
answers yes gives 0.12. A model that declines when the passages do not cover the question
lowers U.

**The test.** Each model's U gets a 95% Clopper–Pearson interval over its correct verdicts.
Oracle against end-to-end U, per model, uses ADR-0024's paired randomization test with U as
the statistic: in each draw, each item's oracle and end-to-end outcomes swap places with
probability one half.

### 1.3 QG: the quote gate as a decline rule

**Measure.** At each stage with a gate, oracle and end-to-end, the gate's precision is the
share of gated answers (a raw yes or no with no verified quote) whose raw verdict was wrong.
The base error rate is the share of all raw yes or no answers at that stage that were
wrong.

**Prediction.**

- For the local generator, end-to-end, the gate's precision is at least 1.5 times the base
  error rate, and a one-sided exact hypergeometric test gives p < 0.025, the level
  ADR-0024's two-sided test applies to one direction.
- For each Claude model, at each stage, the ratio is below 1.5.
- The prediction is refuted if the gate's precision is at or below the base error rate for
  every model at both stages.
- A model and stage with fewer than 10 gated answers is reported but decides nothing.

### 1.4 KP: knowing the verdict against proving it

**Measure.** In the oracle run, for each Claude model m against the local generator l, on
the 214 answerable items: D = (SV_m − SV_l) − (A_m − A_l), where SV is the supported verdict
and A the raw verdict accuracy. Since A − SV is the share of items a model gets right
without support, D is that share for l minus that share for m: the mean, over the items, of
a per-item difference of −1, 0 or 1.

**Prediction.** For every Claude model, D is at least 0.05 and ADR-0024's test on the
per-item differences gives p < 0.05. The prediction is refuted if D is below 0.03 for any
Claude model.

**The test.** ADR-0024's sign-flip test, with its t interval as description; results by
question type are description only.

### 1.5 MD: memorised answers or changed law

**Question.** For each Claude model, is the closed-book verdict-accuracy gap between letters
dated before and after its stated training cutoff larger than the same gap in the oracle
run?

**No prediction.** The cutoff is June 2026 for all three models, and only 6 answerable dev
items are dated after it. The difference in differences would carry a 95% interval of
roughly ±0.34 to ±0.47, so no outcome could support or refute a prediction. The report gives
each Claude model's closed-book and oracle verdict accuracy before and after the cutoff,
with the item counts, as description.
