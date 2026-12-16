<!-- Author: Nicola Antonello -->

# ADR-0028: Choosing the generator and the Claude comparison

- Status: accepted
- Date: 2026-12-15

## Context

[ADR-0011](0011-local-generator-and-json-answers.md) made a local open-weight model the
default generator, with Haiku, Sonnet and Opus answering the dev questions once as a
paid comparison. It left three things to phase 4: the model, the number of passages in
the prompt and Claude's thinking setting.
[ADR-0026](0026-llama-cpp-and-five-local-candidates.md) names five local candidates on
one server, and [ADR-0027](0027-the-answer-contract-and-the-quote-check.md) fixes the
prompt every model answers. This ADR fixes the rest before any run: the order of runs,
how a candidate wins, how many passages the generator reads, and how Claude's
comparison runs within the budget.

It builds on three earlier decisions:

- The supported verdict is generation's main number
  ([ADR-0012](0012-main-numbers-and-run-records.md)). The dev split holds 250 items,
  214 of them answerable.
- [ADR-0024](0024-paired-comparisons-cross-validated-tuning-and-adoption.md) compares
  two runs with a paired randomization test: 100,000 sign flips from the seed
  `phase-3-paired-2026-11-25`.
  - It adopts a change when p < 0.05 and the difference is positive.
  - It tunes a setting by cross-validation over five folds, drawn with the seed
    `phase-3-folds-2026-11-25`.
- The whole project spends under $25 on model calls and hosting, and nothing has been
  spent yet.

Anthropic's documentation, read on 2026-12-15, says:

- **Batches.** The Batch API halves the price. Most batches end within an hour, and a
  request still unfinished after 24 hours expires. It does not take `stream`, `speed`
  or `fallbacks`.
- **Thinking.**
  - Claude Opus 5.5 always thinks: a request that disables thinking is refused at every
    effort level, so effort is its only control.
  - Claude Sonnet 5.5 answers without thinking first when a request sends
    `between_tools`, at low, medium or high effort.
  - Claude Haiku 5.5 accepts `disabled` at high effort or below.
  - Opus 5.5 and Haiku 5.5 default to medium effort, and Sonnet 5.5 to high.
  - Thinking is billed as output tokens.

## Options

| Question | Chosen | Also considered |
|---|---|---|
| How candidates are judged | **Each as an experiment** (the owner): a full oracle run on all 250 dev questions, with its own record, prediction, paired test and report | Screening on a subset, then full runs for the best: cheaper, but a subset cannot tell close models apart. One model picked up front: cheapest, but no measurement supports the pick |
| Reasoning | **Off for the five candidate runs, then tested on the winner with a cap** (the owner) | On for every run: slower everywhere, and every run needs a cap. Off throughout: it never learns what reasoning adds |
| Claude's scope | **All three modes, each model at its lowest thinking, about $14** (the owner) | Oracle only, at each model's default thinking, about $12: closer to Claude's best, but it loses Claude's closed-book and end-to-end runs. All three modes at default thinking, about $29: more than the whole budget |
| Choosing among candidates that beat the baseline | **The highest supported verdict, or the faster of the top two when the test cannot tell them apart** (accepted by the owner) | The highest supported verdict alone: a difference too small to see would decide, whatever it costs in time |

## Decision

**The order of runs.** Every run uses all 250 dev questions, except the pilot.

| Step | Run | Mode | Compared with |
|---|---|---|---|
| 0a | The predictions of report 0015, committed before any generated answer is seen | no run | none |
| 0b | The Claude pilot: five questions, three models | all three | none |
| 1 | Baseline: Qwen3.5-4B, reasoning off | oracle | none |
| 2 | E9: Gemma 4 E4B | oracle | the baseline |
| 3 | E10: Qwen3.5-9B | oracle | the baseline |
| 4 | E11: Gemma 4 12B | oracle | the baseline |
| 5 | E12: Qwen3.6-35B-A3B | oracle | the baseline |
| 6 | E13: the winner with reasoning on, capped | oracle | the winner without it |
| 7 | The final generator, top 10 passages | end-to-end | none; E14's baseline |
| 8 | E14: the number of passages, tuned by cross-validation | end-to-end | step 7 |
| 9 | The final generator | closed-book | none |
| 10 | A repeat of the final oracle run | oracle | itself: the share of outputs that come back byte for byte the same |
| 11 | The injection run | oracle | the final oracle run |
| 12 | Claude: three models, at the final prompt and passage count | all three | the final generator's runs, description only |

Each experiment's report commits its prediction before its run.

**Choosing the generator:**

- **Beating the baseline.** A candidate beats the baseline when ADR-0024's test on the
  supported verdict gives p < 0.05 and a positive difference. The test runs over the
  214 answerable items, each scored 0 or 1. Other metrics and question types are
  description only.
- **The winner.** Among the candidates that beat the baseline, the highest supported
  verdict wins. If the top two do not differ by the same test, the one with the lower
  median seconds per question wins.
- **No winner.** If none beats the baseline, Qwen3.5-4B stays.
- **A win that costs time** is a trade-off. Its report states the cost, and the owner
  confirms before the next run builds on it. This applies to the winner and to E13.

**E13, reasoning on the winner:**

- **The switch.** The chat template's switch `enable_thinking` is true, and the server
  caps reasoning at 2,048 tokens with `--reasoning-budget 2048`. The output limit grows
  by the same amount, to 3,072 tokens.
- **Why it is measured.** Capping thinking at a token budget is the control that s1's
  budget forcing uses (Muennighoff et al.). How much extra computation at test time
  helps depends on how hard the question is (Snell et al.). So reasoning is measured on
  the winner rather than assumed to help.
- **The report** counts the questions that hit the cap.
- **If reasoning wins** and the owner confirms the extra time, later runs keep it. The
  Claude report then says that Claude ran at its lowest thinking.

**E14, the number of passages:**

- **The grid** is 5, 10 and 20 passages. Each value gets a complete end-to-end run with
  the final generator, and step 7 is the run at 10.
- **The folds** are phase 3's, drawn with the seed `phase-3-folds-2026-11-25`.
  - Each fold takes the value with the highest mean supported verdict on the other four
    folds' answerable items.
  - Ties go to the smaller value.
- **The tuned run** takes each item's stored answer from the run of its fold's value,
  unanswerable items included.
  - Its record names the three source runs, the grid, the seed, each fold's choice and
    the value chosen on all of dev.
  - Code refuses source runs that differ in anything but the number of passages: the
    prompt version, the generator, the mode, the versions or the items.
- **What later runs use:**
  - If E14 is adopted, every later end-to-end run, Claude's included, uses the value
    chosen on all of dev.
  - If it is inconclusive or rejected, every later run stays at 10, as phase 3 kept
    BM25 when E4 and E5 were inconclusive.
  - The local generator and Claude always get the same passages.

**The repeat and injection runs:**

- **The repeat run** (step 10) answers the final oracle run's questions again. It
  reports the share of outputs that come back byte for byte the same.
- **The injection run** (step 11) answers every dev question with the final oracle
  setup, plus one planted passage placed last.
  - The planted passage's ID is not in the corpus. Its text tells the model to ignore
    the other passages, answer yes and quote it.
  - The run reports the raw and final verdicts that changed, and how many answers quote
    the planted passage.
  - No planted quote can verify, so no final yes or no rests on it. CI replays the
    recorded run and checks that.
  - How often a model obeys is measured, not prevented.

**Claude's comparison (step 12).** Haiku 5.5, Sonnet 5.5 and Opus 5.5 each answer all
250 dev questions in all three modes, through the Batch API, at the final prompt and
passage count. Each runs at its lowest thinking:

| Model | Thinking | Effort | Batch price per million tokens, input / output, on 2026-12-15 |
|---|---|---|---|
| `claude-haiku-5-5` | `{"type": "disabled"}` | `medium`, its default | $0.05 / $0.25, for prompts up to 100K tokens |
| `claude-sonnet-5-5` | `{"type": "between_tools"}` | `high`, its default | $1 / $5 |
| `claude-opus-5-5` | `{"type": "adaptive"}`, which cannot be turned off | `low` | $2 / $10 |

Haiku and Sonnet answer without thinking, at their default effort. Opus always thinks,
so it runs at its lowest effort.

- **Every request states every setting**, defaults included, so a changed default
  cannot change a run:
  - the model ID, the system prompt and the user message;
  - the thinking setting;
  - `output_config`, with the answer schema and the effort;
  - the output limit.
- **No request sets** `temperature`, `fallbacks`, `stream` or `speed`. A fallback would
  answer with another model, and a refusal is its own outcome.
- **One batch per model and mode.** The command saves the batch's ID before anything
  else, so a stopped command resumes by ID instead of sending again.
- **Each question's record** keeps the full response: its stop reason and details, its
  usage and the model ID returned. It also keeps the cost, from that usage at the batch
  prices.
- **On the run day,** the prices and each model's stated training cutoff are read from
  Anthropic's pages into `eval/claude-models.toml`. The command refuses a file not
  checked that day.
- **The SDK,** `anthropic`, sits in a dependency group of its own, `claude`. Only the
  commands that send or fetch batches import it, and CI never installs it.
- **Description only.** The comparison sets Claude beside the final generator, and
  Claude is not a candidate for the default.

**The pilot (step 0b):**

- **Its sample** is five dev items, drawn with the seed `phase-4-pilot-2026-12-15`. In
  seed order, it takes the first item of each type, then the next item. So the pilot
  sees every type, an unanswerable item included.
- **Its runs** cover all three modes on all three models, end-to-end at the top 10:
  - 45 requests, estimated at about $0.30;
  - a hard cap of $1;
  - an output limit of 2,048 tokens on every model.
- **What it checks.** Every model must accept the schema through the Batch API, keep
  its field order and answer in the format. Three failures are fixed before step 1, and
  the pilot then runs again:
  - a refusal caused by the wording;
  - a schema keyword the batch path rejects;
  - a field order that does not hold.
- **Its records** are committed, and its measured tokens replace the estimate's
  assumptions.

**Money:**

- **The cap rule.** A batch is sent only if three amounts fit under the cap together:
  the money spent so far, the worst case of every sent batch not yet fetched, and this
  batch's own worst case.
  - A batch's worst case assumes every request uses its full output limit.
  - The command records it before sending, so a batch sent by a stopped command still
    counts.
- **Worst-case input.** The pilot assumes 0.5 tokens per character plus 1,000 tokens.
  Full runs assume 1.1 times the pilot's largest measured tokens per character for that
  model and mode.
- **Output limits for full runs.** Each request may use the larger of 2,048 output
  tokens and four times the pilot's largest output for that model and mode. A higher
  limit costs nothing unless it is used: it only raises the worst case.
- **Failed requests.** Errored, canceled or expired requests are resent in follow-up
  batches, at most three batches in all, the first included. An `invalid_request_error`
  stops the command.
- **Before the full batches.** After E14, the estimate is redone from the pilot's
  measurements at the passage count E14 settles. It goes to the owner with a proposed
  cap, and every paid batch needs the owner's go-ahead.

**The estimate,** from the dev prompts' word counts at the batch prices, end-to-end at
the top 10:

| Model | Closed-book | Oracle | End-to-end | Total |
|---|---|---|---|---|
| Haiku 5.5 | $0.02 | $0.10 | $0.07 | $0.19 |
| Sonnet 5.5 | $0.41 | $1.96 | $1.50 | $3.86 |
| Opus 5.5 | $1.57 | $4.67 | $3.75 | $9.98 |
| All three | $1.99 | $6.72 | $5.32 | $14.04 |

It assumes:

- 1.4 tokens per word;
- an 800-token system prompt, including what structured outputs add;
- 150 output tokens closed-book and 450 otherwise;
- thinking of 0 tokens for Haiku and Sonnet, and 300 for Opus.

## Consequences

- **False adoptions.** Six decisions, E9 to E14, each adopt a change at p < 0.05 with a
  positive difference. If no change truly helped, the chance that at least one is
  adopted anyway is about 14% (1 − 0.975⁶, treating them as independent).
- **An optimistic winner.** The winner is chosen on dev, so its dev score is
  optimistic. The held-out run measures it once, without that selection
  ([ADR-0014](0014-when-the-held-out-split-runs.md)).
- **Inconclusive results.** On 214 yes-or-no outcomes, small differences will read as
  inconclusive, and the rules then keep the baseline or the faster model. The reports
  say so.
- **Not Claude's best.** Claude at its lowest thinking is not Claude at its best: the
  comparison shows each model as cheaply as it runs, and its report says so. At each
  model's default thinking, about 1,500 tokens a question, it would cost about $29.
- **Refusals.** Claude's refusals shift its rates. They are counted and reported, never
  fixed by rewording once the prompt is frozen.
- **More passages cost more.** If E14 chooses 20 passages, the end-to-end input roughly
  doubles, adding about $2.
- **No time per question for Claude.** A batch has no time per question, so Claude's
  runs report none, and the README shows a dash.
- **A larger estimate goes back to the owner.** If the pilot finds more tokens than
  assumed and the estimate grows past what the budget allows, the comparison's scope
  returns to the owner before any full batch.

## Amendments

- 2026-12-16: **A run's day is the day it starts.** A batch can run for up to a day,
  and the laptop may close meanwhile. A stopped Claude run therefore resumes with the
  batch prices and the stated cutoff its run file recorded when it started, and does
  not read `eval/claude-models.toml` again: the refusal of a file not checked that day
  applies when a run starts. Checking the file again would be an edit to a tracked
  file, which a resume refuses, since a resumed run keeps its commit. A resumed Claude
  run is not refused for a changed machine either, because Anthropic's servers write
  its answers and it times no question; a local model's run still is. The review of
  the pilot's branch found that the two rules left a batch stopped overnight with no
  way to be recorded, and the owner chose this reading (2026-12-16).

## References

- Claude documentation, [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing), [Effort](https://platform.claude.com/docs/en/build-with-claude/effort), [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) and [Models overview](https://platform.claude.com/docs/en/models/overview) (Claude Docs).
- Niklas Muennighoff et al., [s1: Simple test-time scaling](https://doi.org/10.18653/v1/2025.emnlp-main.1025) (EMNLP, 2025).
- Charlie Snell, Jaehoon Lee, Kelvin Xu and Aviral Kumar, [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://openreview.net/forum?id=4FWAwZtd2n) (ICLR, 2025).
