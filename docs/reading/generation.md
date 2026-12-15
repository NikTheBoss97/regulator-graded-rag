<!-- Author: Nicola Antonello -->

# Generation

Writing answers from retrieved passages, running open-weight models on a laptop, and
making answers checkable. Part of the [reading list](README.md).

## Retrieval-augmented generation

- ★ Chip Huyen, [AI Engineering](https://github.com/chiphuyen/aie-book) (O'Reilly, 2025). A practitioner's textbook and the closest match to this project: chapters 3 and 4 cover evaluation, and chapter 6 covers RAG.
- ★ Dan Jurafsky and James H. Martin, [Speech and Language Processing, 3rd edition draft](https://web.stanford.edu/~jurafsky/slp3/) (online manuscript, 2026). Free online. Chapter 11, "Information Retrieval and RAG", is the textbook route through the core of this project; chapter numbers can move between drafts.
- Nelson F. Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://doi.org/10.1162/tacl_a_00638) (TACL, 2024). Models often miss information in the middle of a long context, so passage order matters. It studied the models of its time, so test the effect on yours.
- Gautier Izacard et al., [Atlas: Few-shot Learning with Retrieval Augmented Language Models](https://jmlr.org/papers/v24/23-0037.html) (JMLR, 2023). From 64 examples, a retrieval-augmented model reaches over 42% on Natural Questions, beating a 540B-parameter model while having 50 times fewer parameters. Why a small local model with good retrieval is a fair default.
- Yunfan Gao et al., [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) (arXiv, 2023). A map of the field: naive, advanced and modular RAG, and how each is evaluated.
- Patrick Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) (NeurIPS, 2020). The paper that named RAG.

## Running models locally

- ★ Tim Dettmers and Luke Zettlemoyer, [The case for 4-bit precision: k-bit Inference Scaling Laws](https://proceedings.mlr.press/v202/dettmers23a.html) (ICML, 2023). At a fixed memory budget, a bigger model at 4 bits almost always beats a smaller one at higher precision. Why the local models run as 4-bit files.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (GitHub). Inference in C and C++ for running models locally, with grammars that constrain the output format.
- llama.cpp, [server README at release b13171](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/server/README.md) (GitHub). The options the local runs pin, such as `--fit`, `--cpu-moe` and `--reasoning-budget`, and an OpenAI-compatible API that takes a JSON schema. It also warns that a prompt cache can make results nondeterministic.
- [Ollama](https://github.com/ollama/ollama) (GitHub). A local model server that can force answers into a JSON schema.
- [Colibri](https://github.com/JustVugg/colibri) (GitHub). An engine for mixture-of-experts models that keeps the busiest experts on the graphics card and the rest in RAM or on disk.
- William Fedus, Barret Zoph and Noam Shazeer, [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/v23/21-0998.html) (JMLR, 2022). A mixture-of-experts model picks different parameters for each input, so it can hold far more parameters at a constant compute cost. Why a 35B model with about 3B active parameters can run on a laptop.

## Decoding and repeatability

- Horace He and Thinking Machines Lab, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (Thinking Machines Lab: Connectionism, 2025). An inference server's answers vary mostly because the batch size, which depends on the server's load, changes the numbers. Why the local server answers one request at a time, with no prompt cache.
- Yifan Song, Guoyin Wang, Sujian Li and Bill Yuchen Lin, [The Good, The Bad, and The Greedy: Evaluation of LLMs Should Not Ignore Non-Determinism](https://doi.org/10.18653/v1/2025.naacl-long.211) (NAACL, 2025). Greedy decoding beat sampling on most of the tasks tested, and the authors argue that evaluations should account for non-determinism. Why the local runs decode greedily.
- Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes and Yejin Choi, [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (ICLR, 2020). Decoding for the most likely text gives bland, repetitive output, the problem nucleus sampling was proposed to fix. The origin of the risk that greedy decoding loops, which the output limit bounds.

## Prompts and answer formats

- Claude documentation, [Prompting best practices: long context prompting](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices#long-context-prompting) (Claude Docs). Long documents go above the question, which improved answers by up to 30% in Anthropic's tests on inputs of 20,000 tokens or more. Why the passages come first and the question last.
- Saibo Geng et al., [JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models](https://arxiv.org/abs/2501.10868) (arXiv, 2025). Six constrained-decoding frameworks, llama.cpp among them, compared on 10,000 real-world JSON schemas for speed, coverage of schema features and output quality. Why the answer schema keeps to keywords both servers enforce.
- Zhi Rui Tam, Cheng-Kuang Wu, Yi-Lin Tsai, Chieh-Yen Lin, Hung-yi Lee and Yun-Nung Chen, [Let Me Speak Freely? A Study On The Impact Of Format Restrictions On Large Language Model Performance](https://doi.org/10.18653/v1/2024.emnlp-industry.91) (EMNLP Industry Track, 2024). Format restrictions such as JSON mode lower reasoning, and stricter formats lower it more. A cost every model here pays alike, since all answer in one schema.
- Jason Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html) (NeurIPS, 2022). Writing intermediate steps before the answer improves arithmetic, commonsense and symbolic reasoning. The idea behind asking for quotes and an explanation before the verdict.

## Reasoning at test time

- Claude documentation, [Effort](https://platform.claude.com/docs/en/build-with-claude/effort) (Claude Docs). How effort and the thinking setting trade answer quality for tokens on each Claude model: Opus 5.5 always thinks, while Haiku 5.5 and Sonnet 5.5 can answer without thinking. Why Claude's comparison runs each model at its lowest thinking.
- Niklas Muennighoff et al., [s1: Simple test-time scaling](https://doi.org/10.18653/v1/2025.emnlp-main.1025) (EMNLP, 2025). Budget forcing ends a model's thinking at a token budget, or extends it by appending "Wait". A 32B model fine-tuned on 1,000 examples beats o1-preview on competition math, and a larger budget lifts it further. The control behind E13's cap on reasoning.
- Charlie Snell, Jaehoon Lee, Kelvin Xu and Aviral Kumar, [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://openreview.net/forum?id=4FWAwZtd2n) (ICLR, 2025). How much extra computation at test time helps depends on the question's difficulty. Spent well, it can beat a model 14 times larger on problems the smaller one sometimes solves. The trade phase 4 measures twice: larger candidates in E9 to E12, more reasoning in E13.

## Checkable answers and declining

- ★ Nelson F. Liu, Tianyi Zhang and Percy Liang, [Evaluating Verifiability in Generative Search Engines](https://doi.org/10.18653/v1/2023.findings-emnlp.467) (Findings of EMNLP, 2023). Defines citation recall and citation precision, and audits four real generative search engines with them.
- Claude documentation, [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) (Claude Docs). How the API forces an answer into a JSON schema, as the paid comparison uses it.
- Claude documentation, [Citations](https://platform.claude.com/docs/en/build-with-claude/citations) (Claude Docs). Built-in citations that point into the documents sent: the first design, now an experiment.
- Claude documentation, [Search results](https://platform.claude.com/docs/en/build-with-claude/search-results) (Claude Docs). The format for passing retrieved passages so that citations point into them.
- Claude documentation, [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) (Claude Docs). Requests sent together at half price, with results within 24 hours; a batch takes no streaming or fallbacks. How the paid comparison sends its questions.
- Adam Tauman Kalai, Ofir Nachum, Santosh S. Vempala and Edwin Zhang, [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664) (arXiv, 2025). Training and evaluation reward guessing over admitting uncertainty, and the fix includes changing how benchmarks score. Why the false-answer rate sits next to accuracy.
- Bingbing Wen et al., [Know Your Limits: A Survey of Abstention in Large Language Models](https://doi.org/10.1162/tacl_a_00754) (TACL, 2025). Methods, benchmarks and metrics for a model declining to answer.
- Tianyu Gao, Howard Yen, Jiatong Yu and Danqi Chen, [Enabling Large Language Models to Generate Text with Citations](https://doi.org/10.18653/v1/2023.emnlp-main.398) (EMNLP, 2023). ALCE, a benchmark with automatic metrics for citation quality.
