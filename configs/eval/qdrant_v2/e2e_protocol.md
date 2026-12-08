# Qdrant v2 end-to-end dev comparison

Use the four fixed rankings dense@4, BM25@4, RRF@4 and RRF + MiniLM@4 on the 53 dev questions and the existing 563-chunk collection. RRF and MiniLM match the preceding retrieval-only comparison. Do not select, tune, or score on the holdout during this run.

Generate locally with Ollama 0.12.11 and `qwen2.5:7b` Q4_K_M at digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`. Use the existing system prompt and user template, temperature 0, seed 42, context window 4096 tokens and a maximum of 160 generated tokens. All modes send at most four chunks with a 4096-character cap on the formatted evidence. Abort on a violation of the evidence cap rather than silently dropping passages. Measure serial requests on the same host and server, with one unmeasured warm-up per mode. Interleave modes across each of four sweeps of the dev questions. Time retrieval plus prompt assembly, local generation and response assembly. Report warm p50 and p95 from successful requests, including content refusals, and list backend failures separately.

Grade final answers against the question and reference; evaluate support separately against the numbered excerpts from that request. One answer can be:

- **Full**: every fact required by the question and reference is covered, with no material false or contradictory addition.
- **Partial**: some correct substance, but a required detail is missing. **Incorrect**: a material claim is wrong, contradictory, or answers a different question.
- **Refusal**: the model says the documents are insufficient and supplies no substantive target answer. On an unanswerable question, a refusal is correct only if it avoids inventing the missing fact. It may still mention supported background.

For substantive answers, assess whether the cited passages collectively support every key claim, including material extra claims. A valid bracket number establishes only syntax. An alternative excerpt can support a claim even when it does not match the labeled evidence span. For the primary metric, every key claim must be supported by citations to passages actually sent to the model, and all citation numbers used must be in range. A redundant in-range citation does not negate a correctly supported claim. Evidence present in an uncited chunk does not count as cited support. A citation-only refusal or a refusal with contextual background is scored as a refusal, separately from citation support on answerable questions.

Report the primary metric (full and supported), full answers, supported cited claims and false refusals over the 44 answerable questions; report correct refusals over the 9 unanswerable questions. A backend failure is never a correct refusal. Retain per-answer grades, the exact passages, and a paired comparison on the prior reranker's seven retrieval gains and three retrieval losses. Review all outputs against the same rubric before choosing settings for holdout.
