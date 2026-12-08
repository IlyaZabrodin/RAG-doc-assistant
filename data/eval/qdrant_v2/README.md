# Qdrant documentation benchmark

The corpus is English Markdown from [Qdrant's documentation at revision 77ec3f5](https://github.com/qdrant/landing_page/tree/77ec3f5884ae59a59fa96e2711209e6f0a3f238a/qdrant-landing/content/documentation) (2026-12-07). [sources.txt](sources.txt) lists the 20 web pages. The local snapshot contains about 41,500 whitespace-delimited tokens, or roughly 76 printed pages at 550 words per page. It covers collections, points, vectors, payloads, indexing, filtering and search. Qdrant v1.12.4 is the vector store for this experiment. The corpus describes a newer documentation snapshot, including features the benchmark server does not need to implement.

Run `python scripts/fetch_qdrant_corpus.py` from the project root to reconstruct `corpus/`. This strips Hugo front matter and shortcodes and keeps source prose, headings, and literal code. Dynamically rendered snippets are outside this snapshot. The downloaded corpus lives locally and can be rebuilt from the pinned revision.

| Question type | Dev | Holdout |
|---|---:|---:|
| Direct fact | 12 | 6 |
| Paraphrase | 12 | 6 |
| Exact term | 12 | 6 |
| Two pieces of evidence | 8 | 4 |
| No answer in corpus | 9 | 5 |
| Total | 53 | 27 |

[dev.jsonl](dev.jsonl) is for iteration. [test.jsonl](test.jsonl) is held for final comparison. Use `fact_group` to keep paraphrases of the same target fact in the same split when adding questions. Each answerable row has a reference answer and one or more verbatim evidence spans with the original relative path and section. `source` mirrors the basename used by the current loader. Each unanswerable row has an empty evidence array and a reference describing the information absent from this snapshot.

## Run the dense baseline

With Qdrant v1.12.4 and Ollama running locally, pull `qwen2.5:7b` in Ollama and install the project with `python -m pip install -e '.[dev]'`. The first run used separate Qdrant and Ollama processes on ports 6335 and 11435. For the standard service ports use 6333 and 11434 below.

```sh
RAG_QDRANT_URL=http://127.0.0.1:6335 \
RAG_OLLAMA_BASE_URL=http://127.0.0.1:11435 \
RAG_LLM_PROVIDER=ollama RAG_LLM_MODEL=qwen2.5:7b \
RAG_LLM_TEMPERATURE=0.1 RAG_EMBEDDING_DEVICE=cpu \
python scripts/evaluate.py \
  --configs configs/eval/qdrant_v2/dense.yaml \
  --corpus data/eval/qdrant_v2/corpus --dataset data/eval/qdrant_v2/dev.jsonl \
  --results-dir eval_results/qdrant_v2/dense --fresh --warmup --skip-ragas
```

The runner rebuilds only the `eval__dense_qdrant_v2` collection and excludes one warm-up request. The JSON checkpoint contains the ranked chunks, the formatted context, generated answer, citation numbers, and separate timings for retrieval and generation. Retrieval time includes the query embedding and Qdrant request. Generation time includes the Ollama request and the surrounding prompt/response work. The baseline uses the service's current 800-character chunks, 150-character overlap and top 4 results.

Evidence recall counts labeled spans present in the top four chunks, ignoring whitespace differences and counting each span once even if multiple chunks contain it. When a different passage supports the same answer, this exact-match metric can undercount usable evidence. The two-evidence metric requires both labeled spans. Numeric citation references outside the actual context range are counted separately from whether a valid reference supports the claim.

## Compare retrieval modes on dev

After running the dense diagnostics, keep the same Qdrant collection and run
`RAG_QDRANT_URL=http://127.0.0.1:6335 python scripts/compare_retrieval.py`.
This writes ranked results and evidence ranks to `eval_results/qdrant_v2/retrieval_comparison/`
without running generation. It compares prefixes at 4, 10 and 20, and uses 20 candidates
per branch for RRF with equal weights and rank constant 60.

The API uses dense by default. Set `RAG_RETRIEVAL_MODE=bm25` or `hybrid` to opt in.
BM25 builds a lexical index from the current Qdrant chunk payloads at query time so
new uploads are visible without a separate index to synchronize. This favors simplicity
for the small local corpus and adds collection reads and tokenization to each lexical query.

## Rerank the frozen hybrid pool

With the same Qdrant collection and the retrieval comparison artifacts present, run
`RAG_QDRANT_URL=http://127.0.0.1:6335 python scripts/compare_reranker.py`.
The runner uses [reranked.yaml](../../../configs/eval/qdrant_v2/reranked.yaml), checks
all 20 input chunks per dev question against the prior RRF ranking, and writes per-query
rankings and timings to `eval_results/qdrant_v2/reranker_comparison/`. Generation is excluded.

The API enables the optional cross-encoder through `RAG_RERANKER_MODEL` with
`RAG_RETRIEVAL_MODE=hybrid`. Use `RAG_RERANKER_REVISION` to pin the model and
`RAG_EMBEDDING_DEVICE` to select the device shared by the embedder and reranker.
The reranker scores the RRF top 20 before the API selects its final results.

## Final holdout result

All four modes used the [frozen protocol](../../../configs/eval/qdrant_v2/final_protocol.md)
and [configuration lock](../../../configs/eval/qdrant_v2/final_lock.json) on the same
27 questions. For the primary metric, a complete correct answer needs supporting
citations for every key claim.

| Mode | Complete and supported | Complete and correct | Cited claims supported | False refusals | Correct refusals | Full request p50 / p95 | Output cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense@4 | 11/22 | 12/22 | 13/22 | 0/22 | 5/5 | 5.10 / 9.83 s | 1 |
| BM25@4 | 13/22 | 14/22 | 15/22 | 1/22 | 5/5 | 5.10 / 9.97 s | 0 |
| RRF@4 | 14/22 | 15/22 | 16/22 | 1/22 | 5/5 | 4.69 / 9.81 s | 1 |
| RRF + MiniLM@4 | 14/22 | 14/22 | 16/22 | 0/22 | 5/5 | 5.56 / 9.77 s | 0 |

RRF@4 is the selected configuration for v2. MiniLM improved 3 paired outcomes,
worsened 3, and left 21 unchanged. This benchmark selection leaves the API defaults
as configured. Raw responses, manual labels, all 27 pairs, and the final report are
in the local directory `eval_results/qdrant_v2/e2e_test/`. The repository includes
the [full holdout report](final_report.md).

To reproduce, use the baseline collection and dev manifests from the preceding steps,
the named cached models, and the local Qdrant and Ollama instances:

```sh
HF_HUB_CACHE="$PWD/.hf_cache/hub" HF_HUB_OFFLINE=1 RAG_LLM_PROVIDER=ollama \
  RAG_QDRANT_URL=http://127.0.0.1:6335 RAG_OLLAMA_BASE_URL=http://127.0.0.1:11435 \
  RAG_EMBEDDING_DEVICE=cpu .venv/bin/python scripts/run_e2e_dev.py --split test
.venv/bin/python scripts/score_e2e_dev.py --split test
```

The runner preserves an existing trace. Use `--resume` to continue a matching
incomplete trace. The scoring command consumes the saved manual judgments. Use a
fresh evaluation set for future changes informed by these holdout errors.
