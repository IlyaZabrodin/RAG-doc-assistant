#!/usr/bin/env python
"""Evaluate retrieval and answers with optional RAGAS scoring.

For every config in ``configs/eval/`` this script:
  1. builds an isolated pipeline (own Qdrant collection, own chunking params),
  2. indexes the evaluation corpus from scratch,
  3. answers every question in the eval dataset through the real pipeline,
  4. saves the ranking, prompt context, answer, and timings,
  5. optionally scores the results with RAGAS:
       - faithfulness        — is the answer grounded in retrieved context?
       - answer relevancy    — does the answer address the question?
       - context precision   — did retrieval rank relevant chunks on top?
  6. prints a markdown summary and saves a report.

Judge model: OpenAI (gpt-4o-mini) if RAG_OPENAI_API_KEY is set, otherwise the
local Ollama model. A local 7B judge works but is noisier — for the final
README numbers prefer the cloud judge (one run costs a few cents).

Usage:
    python scripts/evaluate.py                       # all configs in configs/eval
    python scripts/evaluate.py --configs configs/eval/baseline.yaml
    python scripts/evaluate.py --fresh               # ignore answer checkpoints

Samples are checkpointed per question to ``samples_<config>.json`` in the
results directory (default: ``eval_results/``). Pass ``--fresh`` after changing
the corpus, dataset, or settings to avoid reusing stale samples.
"""

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel

from ragdoc.config import Settings, get_settings
from ragdoc.llm import LLMError
from ragdoc.pipeline import RAGPipeline
from ragdoc.prompts import format_context
from ragdoc.retrieval import RetrievalMode
from ragdoc.schemas import ScoredChunk

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger("evaluate")

DEFAULT_CONFIG_DIR = Path("configs/eval")
DEFAULT_DATASET = Path("data/eval/questions.jsonl")
DEFAULT_CORPUS = Path("data/eval/corpus")
RESULTS_DIR = Path("eval_results")

METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "context_precision"]


class EvalConfig(BaseModel):
    """One experiment: a named set of retrieval hyperparameters."""

    name: str
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    retrieval_mode: RetrievalMode = "dense"
    embedding_model: str | None = None  # None -> use global setting
    reranker_model: str | None = None
    reranker_revision: str | None = None


def load_eval_configs(paths: list[Path]) -> list[EvalConfig]:
    configs = []
    for path in paths:
        with path.open() as f:
            configs.append(EvalConfig(**yaml.safe_load(f)))
    return configs


def load_dataset(path: Path) -> list[dict]:
    """Read the eval set: one JSON object per line with question + reference."""
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_pipeline(base: Settings, cfg: EvalConfig) -> RAGPipeline:
    """Clone global settings with this experiment's overrides applied."""
    overrides: dict = {
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "top_k": cfg.top_k,
        "retrieval_mode": cfg.retrieval_mode,
        "reranker_model": cfg.reranker_model,
        "reranker_revision": cfg.reranker_revision,
    }
    if cfg.embedding_model:
        overrides["embedding_model"] = cfg.embedding_model
    settings = base.model_copy(update=overrides)
    # Isolated collection per experiment so runs never contaminate each other.
    return RAGPipeline.from_settings(settings, collection=f"eval__{cfg.name}")


def match_evidence(item: dict, chunks: list[ScoredChunk]) -> list[int]:
    span = " ".join(item["text"].split())
    return [
        rank for rank, chunk in enumerate(chunks, 1)
        if chunk.source == item["source"] and chunk.page == item.get("page")
        and span in " ".join(chunk.text.split())
    ]


def build_judge(settings: Settings):
    """LLM + embeddings used by RAGAS to grade answers."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        judge_llm = ChatOpenAI(
            model=settings.openai_model, api_key=settings.openai_api_key, temperature=0
        )
        judge_name = f"openai/{settings.openai_model}"
    else:
        from langchain_ollama import ChatOllama

        judge_llm = ChatOllama(
            model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0
        )
        judge_name = f"ollama/{settings.llm_model}"

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return LangchainLLMWrapper(judge_llm), LangchainEmbeddingsWrapper(embeddings), judge_name


def answer_with_retry(
    pipeline: RAGPipeline, question: str, chunks: list[ScoredChunk], attempts: int = 4
):
    """Retry transient LLM failures (e.g. Ollama 500 right after an OOM restart).

    Backoff is generous on purpose: after the OOM-killer takes Ollama down,
    the service needs time to come back and reload the model.
    """
    for attempt in range(1, attempts + 1):
        try:
            return pipeline.answer_from_chunks(question, chunks)
        except LLMError:
            if attempt == attempts:
                raise
            delay = 15.0 * 2 ** (attempt - 1)
            logger.warning(
                "Generation failed (attempt %d/%d), retrying in %.0fs",
                attempt, attempts, delay, exc_info=True,
            )
            time.sleep(delay)


def run_config(
    cfg: EvalConfig, base_settings: Settings, dataset: list[dict], corpus: Path,
    checkpoint: Path, warmup: bool = False,
) -> list[dict]:
    """Index the corpus and answer all questions through the real pipeline.

    Answers are checkpointed to ``checkpoint`` after every question, so an
    interrupted run resumes where it stopped instead of re-answering from 1.
    """
    logger.info("=== config '%s': chunk_size=%d overlap=%d top_k=%d ===",
                cfg.name, cfg.chunk_size, cfg.chunk_overlap, cfg.top_k)

    samples: list[dict] = []
    if checkpoint.exists():
        samples = json.loads(checkpoint.read_text())
        logger.info("Resuming '%s' from checkpoint: %d/%d answers done",
                    cfg.name, len(samples), len(dataset))
        if len(samples) >= len(dataset):
            return samples

    pipeline = build_pipeline(base_settings, cfg)
    n_chunks = pipeline.ingest_path(corpus, recreate=True)
    logger.info("Indexed %d chunks", n_chunks)
    if warmup and dataset:
        logger.info("Warming up retrieval and generation")
        question = dataset[0]["question"]
        answer_with_retry(pipeline, question, pipeline.retrieve(question))

    for i, row in enumerate(dataset[len(samples):], start=len(samples) + 1):
        question = row["question"]
        logger.info("[%d/%d] %s", i, len(dataset), question[:80])
        start = time.perf_counter()
        chunks = pipeline.retrieve(question)
        search_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        answer = None
        status = "no_context" if not chunks else "ok"
        try:
            answer = answer_with_retry(pipeline, question, chunks).answer
        except LLMError:
            logger.exception("Generation unavailable for question %s", row.get("id", i))
            status = "generation_error"
        generation_ms = (time.perf_counter() - start) * 1000 if chunks else None
        citations = [int(ref) for ref in re.findall(r"\[(\d+)\]", answer or "")]
        evidence = [
            {**item, "matched_ranks": match_evidence(item, chunks)}
            for item in row.get("evidence", [])
        ]
        samples.append(
            {
                "id": row.get("id", str(i)),
                "type": row.get("type"),
                "answerable": row.get("answerable"),
                "user_input": question,
                "response": answer,
                "status": status,
                "citations": citations,
                "invalid_citations": [ref for ref in citations if not 1 <= ref <= len(chunks)],
                "ranking": [
                    {"rank": rank, **chunk.model_dump()} for rank, chunk in enumerate(chunks, 1)
                ],
                "context": format_context(chunks) if chunks else None,
                "retrieved_contexts": [chunk.text for chunk in chunks],
                "reference": row["reference"],
                "evidence": evidence,
                "search_ms": round(search_ms, 3),
                "generation_ms": round(generation_ms, 3) if generation_ms is not None else None,
            }
        )
        checkpoint.write_text(json.dumps(samples, ensure_ascii=False, indent=2))
    return samples


def score_with_ragas(samples: list[dict], judge_llm, judge_embeddings) -> "pd.DataFrame":
    """Run RAGAS metrics over collected samples."""
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig

    fields = ("user_input", "response", "retrieved_contexts", "reference")
    dataset = EvaluationDataset(samples=[
        SingleTurnSample(**{field: s[field] for field in fields})
        for s in samples if s.get("status", "ok") == "ok"
    ])
    metrics = [
        Faithfulness(),                      # answer grounded in context?
        ResponseRelevancy(),                 # answer addresses the question?
        LLMContextPrecisionWithReference(),  # relevant chunks ranked high?
    ]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        # Local judges are slow: no parallelism, generous timeout.
        run_config=RunConfig(max_workers=1, timeout=600),
    )
    df = result.to_pandas()
    # RAGAS names this column after the metric class, not "context_precision".
    return df.rename(columns={"llm_context_precision_with_reference": "context_precision"})


def render_retrieval_report(samples: list[dict], top_k: int, mode: str = "dense") -> str:
    def ratio(count: int, total: int) -> str:
        return f"{count}/{total} ({count / total:.1%})" if total else "—"

    lines = [
        f"# {mode} retrieval at k={top_k}", "",
        "| Type | Questions | Evidence recall | All evidence found | Invalid citations |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = [("All", samples)]
    for kind in sorted({s["type"] for s in samples if s.get("type")}):
        groups.append((kind, [s for s in samples if s["type"] == kind]))
    for kind, group in groups:
        labeled = [s["evidence"] for s in group if s.get("evidence")]
        evidence = [item for items in labeled for item in items]
        answered = [s for s in group if s.get("status") == "ok"]
        recall = ratio(sum(bool(e["matched_ranks"]) for e in evidence), len(evidence))
        full = ratio(
            sum(all(e["matched_ranks"] for e in items) for items in labeled), len(labeled)
        )
        invalid = ratio(sum(bool(s["invalid_citations"]) for s in answered), len(answered))
        lines.append(f"| {kind} | {len(group)} | {recall} | {full} | {invalid} |")

    lines.append("")
    for key in ("search_ms", "generation_ms"):
        timings = [
            s[key] for s in samples if s.get("status") == "ok" and s.get(key) is not None
        ]
        if timings:
            p95 = statistics.quantiles(timings, n=100, method="inclusive")[94] \
                if len(timings) > 1 else timings[0]
            lines.append(
                f"- {key}: p50 {statistics.median(timings):.1f} ms, "
                f"p95 {p95:.1f} ms (n={len(timings)})"
            )
    failures = sum(s.get("status") in {"generation_error", "empty_index"} for s in samples)
    lines.append(f"- Failed requests: {failures}/{len(samples)}")
    if no_context := sum(s.get("status") == "no_context" for s in samples):
        lines.append(f"- No retrieved context: {no_context}/{len(samples)}")
    return "\n".join(lines) + "\n"


def render_report(summary: dict[str, dict[str, float]], judge_name: str) -> str:
    """Markdown comparison table, ready to paste into the README."""
    lines = [
        "# Evaluation report",
        "",
        f"- judge: `{judge_name}`",
        f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| config | " + " | ".join(METRIC_COLUMNS) + " |",
        "|---|" + "---|" * len(METRIC_COLUMNS),
    ]
    for name, metrics in summary.items():
        cells = " | ".join(f"{metrics.get(m, float('nan')):.3f}" for m in METRIC_COLUMNS)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RAG configs with RAGAS metrics")
    parser.add_argument(
        "--configs", nargs="*", type=Path,
        help=f"YAML config files (default: all in {DEFAULT_CONFIG_DIR})",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--skip-ragas", action="store_true", help="skip the optional judge pass")
    parser.add_argument("--warmup", action="store_true", help="exclude one warm-up request")
    parser.add_argument(
        "--fresh", action="store_true",
        help="ignore existing answer checkpoints and regenerate from scratch",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    config_paths = args.configs or sorted(DEFAULT_CONFIG_DIR.glob("*.yaml"))
    if len(config_paths) == 0:
        logger.error("No eval configs found in %s", DEFAULT_CONFIG_DIR)
        return 1

    configs = load_eval_configs(config_paths)
    dataset = load_dataset(args.dataset)
    base_settings = get_settings()
    if not args.skip_ragas:
        judge_llm, judge_embeddings, judge_name = build_judge(base_settings)
        logger.info("Judge: %s | %d questions | %d configs", judge_name, len(dataset), len(configs))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, float]] = {}
    completed = 0

    for cfg in configs:
        checkpoint = args.results_dir / f"samples_{cfg.name}.json"
        if args.fresh:
            checkpoint.unlink(missing_ok=True)
        try:
            samples = run_config(cfg, base_settings, dataset, args.corpus, checkpoint, args.warmup)
            if args.skip_ragas or any(s.get("evidence") for s in samples):
                retrieval = render_retrieval_report(samples, cfg.top_k, cfg.retrieval_mode)
                (args.results_dir / f"retrieval_{cfg.name}.md").write_text(retrieval)
            if args.skip_ragas:
                print(retrieval)
                completed += 1
                continue
            df = score_with_ragas(samples, judge_llm, judge_embeddings)
        except Exception:
            logger.exception("config '%s' failed, skipping (previous results kept)", cfg.name)
            continue
        completed += 1
        df.to_csv(args.results_dir / f"details_{cfg.name}.csv", index=False)
        # Mean over questions -> one number per metric per config.
        summary[cfg.name] = {
            m: float(df[m].mean()) for m in METRIC_COLUMNS if m in df.columns
        }
        logger.info("config '%s': %s", cfg.name, summary[cfg.name])

        # Persist after every config so a later failure can't erase earlier results.
        report = render_report(summary, judge_name)
        (args.results_dir / "report.md").write_text(report)
        (args.results_dir / "results.json").write_text(json.dumps(summary, indent=2))

    if not completed:
        logger.error("All configs failed, nothing to report")
        return 1

    if summary:
        print("\n" + render_report(summary, judge_name))
    print(f"Results: {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
