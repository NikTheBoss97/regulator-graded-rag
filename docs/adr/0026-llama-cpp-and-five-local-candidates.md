<!-- Author: Nicola Antonello -->

# ADR-0026: llama.cpp and five local candidates

- Status: accepted
- Date: 2026-12-15
- Supersedes: in [ADR-0011](0011-local-generator-and-json-answers.md), the choice of
  server it left to phase 4, and Qwen3.6-35B-A3B run through Colibri

## Context

[ADR-0011](0011-local-generator-and-json-answers.md) made a local open-weight model the
default generator: a 4-bit file under Apache-2.0 or MIT from a known publisher, pinned by
its checksum, that always picks the most likely next token. It left the server to phase
4, among llama.cpp, Ollama and Colibri, and planned the largest candidate,
Qwen3.6-35B-A3B, through Colibri.

The phase 4 design, approved by the owner on 2026-12-15, asks four things of the server.
It must enforce the answer's JSON schema
([ADR-0027](0027-the-answer-contract-and-the-quote-check.md)), give the same answer to the
same prompt, return the log-probabilities at the verdict's token, which show how sure a
model was of its verdict, and cap reasoning at a number of tokens for E13
([ADR-0028](0028-choosing-the-generator-and-the-claude-comparison.md)). Published runs
come from the Windows laptop: an RTX 4070 Laptop GPU with 8,188 MiB (driver 621.47),
31.7 GB of RAM, an i9-13900HX and about 195 GB of free disk.

## Options

| Server | Why chosen or not |
|---|---|
| **llama.cpp for all five candidates** | Chosen by the owner. One server for every candidate, so two candidates differ only in their model files. Its server turns a JSON schema into a grammar the answer must follow, takes a seed, caps reasoning at a number of tokens, and can keep a mixture-of-experts model's experts in RAM. |
| Colibri | On Windows it builds its engine for Vulkan, since it builds for CUDA only on Linux. Its API documentation says that no engine seeds its requests yet, and it documents no schema enforcement. |
| Ollama | It takes a JSON schema and a seed, and has documented log-probabilities since v0.12.11 (November 2025). But its thinking switch takes on, off or a named level, never a number of tokens, so it cannot cap reasoning as E13 needs, and it adds a layer of its own over the model runtime. |

## Decision

**The server is llama.cpp release b13171** (11 December 2026, commit
`88405c1afe4557e6e90e078650d94d61a3a568aa`), the official Windows build for CUDA 12.4,
run directly on Windows rather than in Docker, so the 35B model can use all the RAM.

- It is pinned by its tag and by the SHA-256 digests GitHub publishes for its two files:
  - `llama-b13171-bin-win-cuda-12.4-x64.zip`, 377,856,069 bytes,
    `eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b`;
  - `cudart-llama-bin-win-cuda-12.4-x64.zip`, its CUDA runtime, 391,443,627 bytes,
    `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.
- It is installed in a git-ignored folder. The build is for CUDA 12.4 rather than 13.5:
  driver 621.47 runs both, and 13.5 adds nothing phase 4 needs.
- Every local run in phase 4 uses this one build, so a new build is a new configuration.

**The run command starts the server itself**, so the record holds its exact command line:

```
llama-server -m <gguf> --host 127.0.0.1 --port 18080 --no-webui --fit off -c <context> -ngl <layers> -np 1 --no-cache-prompt --temp 0 --seed 0 --reasoning-format deepseek --reasoning-budget <0 or 2048>
```

- It listens on 127.0.0.1 only, with the web page off.
- One slot and no prompt cache, so no answer depends on the question asked before it.
  llama.cpp's README warns that a reused prompt cache can change results, because the
  numbers are not always the same for different batch sizes.
- `--fit off`: by default the server changes settings left unset so that the model fits
  in memory. With it off, every setting the record shows is the one used.
- The context size and the number of layers on the GPU come from the candidate's config.
  The context is the longest dev prompt plus the output limit, rounded up to 1,024
  tokens. The layer count is the largest that starts the server and holds that prompt,
  found by a smoke test before the candidate's run.
- `--cpu-moe` is added for the 35B model, so its experts' weights stay in RAM.
- `--reasoning-budget` is 0, so the server keeps reasoning off, except in E13, which
  caps it at 2,048 tokens (ADR-0028).
- Before the server starts, the command checks the model file's SHA-256. It waits for
  `/health`, records `/props`, refuses a server already on the port or one that names
  another model, and stops the server at the end. A path in a record is relative to the
  repository or a file name only, so no record holds the owner's home folder.
- Before the first question, it counts every prompt's tokens with the server's
  tokenizer. If any prompt plus the output limit does not fit the context, it stops, so
  no prompt is ever cut.

**Each request** sets:

- temperature 0 and seed 0;
- the answer schema as its `response_format`;
- reasoning off: `chat_template_kwargs: {"enable_thinking": false}`, backed by the
  server's budget of 0. Gemma 4 thinks only when its system prompt starts with
  `<|think|>`, which the shared prompt never does. A chat template that ignores the
  switch stops the run, and the owner decides;
- `logprobs` with the top 5 tokens, so the record can keep the log-probabilities at the
  verdict's first token. If the server returns none while the schema is on, they are
  dropped and the record says so;
- at most 1,024 output tokens. An answer cut off there is a format failure.

**The candidates** run smallest file first. All five are Apache-2.0 and not gated, and
each is a 4-bit GGUF file, read from the Hugging Face API on 2026-12-15:

| Step | Repository | Revision | File | Bytes | SHA-256 |
|---|---|---|---|---|---|
| Baseline | ggml-org/Qwen3.5-4B-GGUF | 8d43d974efc48399cb58957ad49c8b26bf5a109c | Qwen3.5-4B-Q4_K_M.gguf | 3,032,091,584 | 217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14 |
| E9 | google/gemma-4-E4B-it-qat-q4_0-gguf | 4b4a2c1d584be7264f87aac328a1bc739ce81b6c | gemma-4-E4B_q4_0-it.gguf | 5,154,941,280 | 676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee |
| E10 | lmstudio-community/Qwen3.5-9B-GGUF | 1379f25c6b505a3fc737bd7818cb09389cf807c1 | Qwen3.5-9B-Q4_K_M.gguf | 5,627,044,256 | cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13 |
| E11 | google/gemma-4-12B-it-qat-q4_0-gguf | 29d097773436b69ff9feafd636ab4cf873786537 | gemma-4-12b-it-qat-q4_0.gguf | 6,975,879,296 | 93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b |
| E12 | ggml-org/Qwen3.6-35B-A3B-GGUF | 52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a | Qwen3.6-35B-A3B-Q4_K_M.gguf | 20,542,732,576 | f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8 |

- The files download by revision through `huggingface_hub` into its cache, about 41 GB
  in all, and each download needs the owner's go-ahead with its name, source and size.
- Google's two files are Q4_0 files from quantization-aware training.
- Qwen3.5-9B's file comes from LM Studio, because neither Qwen nor ggml-org publishes one.
  LM Studio made it with llama.cpp's standard quantizer (release b8185), and its card
  names no calibration data, like ggml-org's files for the other two Qwen models.
  Unsloth's file follows its own mixed-precision recipe ("Dynamic 2.0"), and
  Bartowski's is calibrated with an importance matrix from his own text; either would
  add a second difference to the comparison.
- The order changes no verdict, because each candidate is compared with the same
  baseline.

**Decoding is greedy**, as ADR-0011 decided, although both model cards recommend
sampling: for Qwen3.5 without thinking, temperature 0.7, top-p 0.8, top-k 20 and a
presence penalty of 1.5; for Gemma 4, temperature 1.0, top-p 0.95 and top-k 64. Greedy
decoding keeps runs repeatable, and a presence penalty would push a model away from
repeating the passages' words, which copying a quote needs.

## Consequences

- A Gemma candidate differs from the Qwen baseline in its model and in how its 4-bit file
  was made: by quantization-aware training rather than llama.cpp's standard quantizer.
- Greedy decoding can fall into repetition (Holtzman et al.), more likely with reasoning
  on. The output limit bounds it, and an answer cut off there is a format failure.
  Greedy decoding beat sampling on most of the tasks Song et al. tested.
- A server's numbers can change with how it batches requests together (He). One slot and
  no prompt cache take away the batching that other requests would cause, but a
  graphics card's arithmetic is still not guaranteed to repeat bit for bit. The repeat
  run measures the share of answers that come back byte for byte the same, and the
  report gives any mismatch.
- The server runs on Windows, outside Docker and CI. Tests replay recorded replies, and
  real models run only in a smoke test that is skipped unless asked for.
- Qwen3.6-35B-A3B's experts take about 20.5 GB of the 31.7 GB of RAM, and its prompts are
  processed partly on the CPU, so one run may take most of a day on an idle machine.
- Gemma 4 12B's 6.98 GB file leaves about 1 GB of the 8 GB card for the context cache.
  Long oracle prompts may need layers on the CPU, which slows it; if even that cannot
  hold the longest prompt, the owner decides.
- Unverified until the smoke tests run: whether the chat endpoint returns
  log-probabilities while the schema is on, since the README documents them only for
  `/completion`; reasoning followed by schema-valid JSON, read in llama.cpp's code but
  not run; and Gemma 4's thinking under the cap.

## Amendments

- 2026-12-17: **The fit command, not a smoke test, finds a config's context and
  layers.** `python -m regulator_graded_rag.llama fit --config <config>` counts every
  dev prompt's tokens with the server's tokenizer on a server with no layer on the GPU,
  sets the context to the longest prompt plus the output limit, rounded up to whole
  blocks of 1,024 tokens, and then finds the most GPU layers that prefill that prompt,
  trying every layer first. The config pins both numbers. For the baseline, the longest
  dev prompt (23-0026-Q1, 32,488 tokens) gives a context of 33,792, and all 99 layers
  fit.
- 2026-12-17: **What the smoke test and the baseline verified.** On the pinned build,
  Qwen3.5-4B's replies from the chat endpoint carry log-probabilities while the schema
  is on (all 250 of the baseline's), and a reply that reasons under a budget still gives
  schema-valid JSON after its thought. Gemma 4's thinking under the cap is still
  unverified.
- 2026-12-17: **The five log-probabilities at the verdict are the model's, from before
  the schema's grammar.** Tokens the schema forbids at that position appear among them:
  in the baseline's 249 replies that hold a verdict, "covered" 165 times, "Yes" 60 and
  "maybe" 40. A measure of how sure a model was of its verdict therefore renormalizes
  over the first tokens the schema allows there, yes, no and not, which were among the
  five in all 249.

## References

- llama.cpp, [server README at release b13171](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/server/README.md) and [release b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) (GitHub).
- Colibri, [API documentation at v2.4.0](https://github.com/JustVugg/colibri/blob/v2.4.0/docs/api.md) (GitHub); Ollama, [OpenAPI description](https://github.com/ollama/ollama/blob/v0.40.22/docs/openapi.yaml) and [thinking](https://github.com/ollama/ollama/blob/v0.40.22/docs/capabilities/thinking.mdx) at v0.40.22 (GitHub).
- Model cards: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) (Hugging Face).
- Horace He and Thinking Machines Lab, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (Thinking Machines Lab: Connectionism, 2025).
- Yifan Song, Guoyin Wang, Sujian Li and Bill Yuchen Lin, [The Good, The Bad, and The Greedy: Evaluation of LLMs Should Not Ignore Non-Determinism](https://doi.org/10.18653/v1/2025.naacl-long.211) (NAACL, 2025).
- Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes and Yejin Choi, [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (ICLR, 2020).
