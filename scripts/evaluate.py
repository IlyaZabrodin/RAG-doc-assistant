#!/usr/bin/env python
"""RAGAS evaluation: measure answer quality and compare retrieval configs.

For every config in ``configs/eval/`` this script:
  1. builds an isolated pipeline (own Qdrant collection, own chunking params),
  2. indexes the evaluation corpus from scratch,
  3. answers every question in the eval dataset through the real pipeline,
  4. scores the results with RAGAS:
       - faithfulness        — is the answer grounded in retrieved context?
       - answer relevancy    — does the answer address the question?
       - context precision   — did retrieval rank relevant chunks on top?
  5. prints a side-by-side markdown table and saves a report.

Judge model: OpenAI (gpt-4o-mini) if RAG_OPENAI_API_KEY is set, otherwise the
local Ollama model. A local 7B judge works but is noisier — for the final
README numbers prefer the cloud judge (one run costs a few cents).

Usage:
    python scripts/evaluate.py                       # all configs in configs/eval
    python scripts/evaluate.py --configs configs/eval/baseline.yaml
    python scripts/evaluate.py --fresh               # ignore answer checkpoints

Generated answers are checkpointed per question to
``eval_results/samples_<config>.json`` — if a run dies mid-config (e.g. the
local Ollama judge gets OOM-killed), the next run resumes from the last
answered question instead of starting over. Pass ``--fresh`` after changing
a config's parameters, otherwise stale checkpointed answers will be scored.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel

from ragdoc.config import Settings, get_settings
from ragdoc.pipeline import RAGPipeline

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
    embedding_model: str | None = None  # None -> use global setting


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
    }
    if cfg.embedding_model:
        overrides["embedding_model"] = cfg.embedding_model
    settings = base.model_copy(update=overrides)
    # Isolated collection per experiment so runs never contaminate each other.
    return RAGPipeline.from_settings(settings, collection=f"eval__{cfg.name}")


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


def ask_with_retry(pipeline: RAGPipeline, question: str, attempts: int = 4):
    """Retry transient LLM failures (e.g. Ollama 500 right after an OOM restart).

    Backoff is generous on purpose: after the OOM-killer takes Ollama down,
    the service needs time to come back and reload the model.
    """
    for attempt in range(1, attempts + 1):
        try:
            return pipeline.ask(question)
        except Exception:
            if attempt == attempts:
                raise
            delay = 15.0 * 2 ** (attempt - 1)
            logger.warning(
                "ask() failed (attempt %d/%d), retrying in %.0fs",
                attempt, attempts, delay, exc_info=True,
            )
            time.sleep(delay)


def run_config(
    cfg: EvalConfig, base_settings: Settings, dataset: list[dict], corpus: Path,
    checkpoint: Path,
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

    for i, row in enumerate(dataset[len(samples):], start=len(samples) + 1):
        question = row["question"]
        logger.info("[%d/%d] %s", i, len(dataset), question[:80])
        response = ask_with_retry(pipeline, question)
        samples.append(
            {
                "user_input": question,
                "response": response.answer,
                "retrieved_contexts": [s.text for s in response.sources],
                "reference": row["reference"],
            }
        )
        checkpoint.write_text(json.dumps(samples, ensure_ascii=False, indent=2))
    return samples


def score_with_ragas(samples: list[dict], judge_llm, judge_embeddings) -> pd.DataFrame:
    """Run RAGAS metrics over collected samples."""
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig

    dataset = EvaluationDataset(samples=[SingleTurnSample(**s) for s in samples])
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
    judge_llm, judge_embeddings, judge_name = build_judge(base_settings)
    logger.info("Judge: %s | %d questions | %d configs", judge_name, len(dataset), len(configs))

    RESULTS_DIR.mkdir(exist_ok=True)
    summary: dict[str, dict[str, float]] = {}

    for cfg in configs:
        checkpoint = RESULTS_DIR / f"samples_{cfg.name}.json"
        if args.fresh:
            checkpoint.unlink(missing_ok=True)
        try:
            samples = run_config(cfg, base_settings, dataset, args.corpus, checkpoint)
            df = score_with_ragas(samples, judge_llm, judge_embeddings)
        except Exception:
            logger.exception("config '%s' failed, skipping (previous results kept)", cfg.name)
            continue
        df.to_csv(RESULTS_DIR / f"details_{cfg.name}.csv", index=False)
        # Mean over questions -> one number per metric per config.
        summary[cfg.name] = {
            m: float(df[m].mean()) for m in METRIC_COLUMNS if m in df.columns
        }
        logger.info("config '%s': %s", cfg.name, summary[cfg.name])

        # Persist after every config so a later failure can't erase earlier results.
        report = render_report(summary, judge_name)
        (RESULTS_DIR / "report.md").write_text(report)
        (RESULTS_DIR / "results.json").write_text(json.dumps(summary, indent=2))

    if not summary:
        logger.error("All configs failed, nothing to report")
        return 1

    print("\n" + render_report(summary, judge_name))
    print(f"Saved: {RESULTS_DIR}/report.md, results.json, details_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
