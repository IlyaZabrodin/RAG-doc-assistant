"""Reproduce a warmed, interleaved comparison on the frozen Qdrant corpus."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx
from compare_retrieval import BASELINE, DATA, sha256
from evaluate import load_dataset, load_eval_configs

from ragdoc.config import get_settings
from ragdoc.ingestion import load_path
from ragdoc.pipeline import RAGPipeline
from ragdoc.prompts import SYSTEM_PROMPT, build_user_prompt, format_context

ROOT = BASELINE.parent
OUTPUT = ROOT / "e2e_dev"
PROTOCOL = Path("configs/eval/qdrant_v2/e2e_protocol.md")
FINAL_PROTOCOL = PROTOCOL.with_name("final_protocol.md")
FINAL_LOCK = PROTOCOL.with_name("final_lock.json")
MODES = ("dense", "bm25", "rrf", "minilm")
TOP_K = 4
EVIDENCE_CAP = 4096
OPTIONS = {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 160}


class FixedGenerator:
    def __init__(self, client: httpx.Client, model: str) -> None:
        self.client = client
        self.model = model
        self.details: dict = {}

    def generate(self, system: str, user: str) -> str:
        data = self.client.post("/api/chat", json={
            "model": self.model, "stream": False, "keep_alive": "30m",
            "options": OPTIONS,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }).raise_for_status().json()
        self.details = {k: data.get(k) for k in (
            "done_reason", "load_duration", "prompt_eval_count", "eval_count",
        )}
        return data["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--resume", action="store_true", help="continue a matching trace")
    args = parser.parse_args()
    output = ROOT / f"e2e_{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "answers.jsonl"
    if trace.exists() and not args.resume:
        raise FileExistsError(f"Existing trace: {trace}")
    frozen = json.loads((BASELINE / "run_manifest.json").read_text())
    dataset_path = DATA / f"{args.split}.jsonl"
    if args.split == "dev":
        if sha256(dataset_path) != frozen["dataset_sha256"]:
            raise ValueError("The dev dataset differs from baseline")
    else:
        lock = json.loads(FINAL_LOCK.read_text())
        if any(sha256(Path(path)) != digest for path, digest in lock["sha256"].items()):
            raise ValueError("A frozen holdout input or configuration changed")
    corpus = DATA / "corpus"
    if {
        str(p.relative_to(corpus)): sha256(p) for p in sorted(corpus.rglob("*.md"))
    } != frozen["corpus_sha256"]:
        raise ValueError("The corpus differs from baseline")
    dataset = load_dataset(dataset_path)
    assert len(dataset) == (53 if args.split == "dev" else 27)
    assert len({r["id"] for r in dataset}) == len(dataset)
    assert all(r["id"].startswith(f"qd-{args.split}-") for r in dataset)
    retrieval_dir = ROOT / "retrieval_comparison"
    reranker_dir = ROOT / "reranker_comparison"
    prior = {}
    if args.split == "dev":
        retrieval = json.loads((retrieval_dir / "rankings.json").read_text())
        reranked = json.loads((reranker_dir / "rankings.json").read_text())
        prior = {
            a["id"]: {**a["rankings"], "minilm": b["reranked"]}
            for a, b in zip(retrieval, reranked, strict=True) if a["id"] == b["id"]
        }
        assert len(prior) == len(dataset)
    assert sha256(Path(frozen["config"])) == frozen["config_sha256"]
    cfg_path = Path("configs/eval/qdrant_v2/reranked.yaml")
    cfg, = load_eval_configs([cfg_path])
    settings = get_settings()
    assert settings.embedding_device.lower() == frozen["embedder"]["device"].lower()
    assert cfg.embedding_model == frozen["embedder"]["model"] and cfg.top_k == TOP_K
    qdrant = httpx.get(settings.qdrant_url).raise_for_status().json()
    assert qdrant["version"] == frozen["qdrant"]

    pipeline = RAGPipeline.from_settings(settings.model_copy(update={
        "embedding_model": cfg.embedding_model, "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap, "top_k": TOP_K, "retrieval_mode": "hybrid",
        "reranker_model": cfg.reranker_model, "reranker_revision": cfg.reranker_revision,
    }), collection=frozen["collection"])
    full_reranker = pipeline.reranker
    assert full_reranker is not None and pipeline.store.count() == frozen["chunks"]
    if args.split == "test":
        indexed = Counter((c.source, c.page, c.text) for c in pipeline.store.iter_chunks())
        expected = Counter(
            (c.source, c.page, c.text)
            for c in pipeline.chunker.split_documents(load_path(corpus))
        )
        if indexed != expected:
            raise ValueError("The active collection differs from the frozen chunk snapshot")
    with httpx.Client(base_url=settings.ollama_base_url, timeout=180) as client:
        version = client.get("/api/version").raise_for_status().json()["version"]
        model = frozen["generator"]["model"]
        tag = next(m for m in client.get("/api/tags").raise_for_status().json()["models"]
                   if m["name"] == model)
        assert f"ollama {version}" == frozen["generator"]["backend"]
        assert tag["digest"] == frozen["generator"]["digest"]
        generator = FixedGenerator(client, model)
        pipeline.llm = generator
        metadata = {
            "split": args.split,
            "protocol_sha256": sha256(PROTOCOL), "dataset_sha256": sha256(dataset_path),
            "reranker_config_sha256": sha256(cfg_path),
            "retrieval_rankings_sha256": sha256(retrieval_dir / "rankings.json"),
            "reranker_rankings_sha256": sha256(reranker_dir / "rankings.json"),
            "corpus_revision": frozen["corpus_revision"], "collection": frozen["collection"],
            "model": model, "model_digest": tag["digest"], "ollama_version": version,
            "system_prompt": SYSTEM_PROMPT, "options": OPTIONS, "evidence_char_cap": EVIDENCE_CAP,
            "top_k": TOP_K, "warmup_per_mode": 1, "methods": MODES,
            "embedding_device": settings.embedding_device, "hardware": frozen["hardware"],
        }
        if args.split == "test":
            metadata["holdout_lock_sha256"] = sha256(FINAL_LOCK)
            metadata["holdout_protocol_sha256"] = sha256(FINAL_PROTOCOL)
            reference = json.loads((OUTPUT / "manifest.json").read_text())
            for key in ("system_prompt", "options", "top_k", "methods", "evidence_char_cap"):
                if json.dumps(metadata[key]) != json.dumps(reference[key]):
                    raise ValueError(f"{key} differs from the dev protocol")
        schedule = [
            (sweep, idx, row, MODES[(idx + sweep) % len(MODES)])
            for sweep in range(len(MODES)) for idx, row in enumerate(dataset)
        ]
        completed = []
        if trace.exists():
            saved = json.loads((output / "manifest.json").read_text())
            if json.dumps(saved, sort_keys=True) != json.dumps(metadata, sort_keys=True):
                raise ValueError("The checkpoint's manifest does not match this run")
            completed = [json.loads(line) for line in trace.read_text().splitlines()]
            if len(completed) > len(schedule) or any(
                (saved["id"], saved["mode"]) != (row["id"], mode)
                for saved, (_, _, row, mode) in zip(
                    completed, schedule[:len(completed)], strict=True,
                )
            ):
                raise ValueError("The checkpoint does not match the fixed request order")
            if len(completed) == len(schedule):
                print(f"All {len(completed)} requests are already saved.")
                return
        else:
            (output / "manifest.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            )

        def request(row: dict, mode: str) -> dict:
            pipeline.retrieval_mode = "hybrid" if mode in {"rrf", "minilm"} else mode
            pipeline.reranker = full_reranker if mode == "minilm" else None
            generator.details = {}
            start = perf_counter()
            chunks = pipeline.retrieve(row["question"], TOP_K)
            retrieved = perf_counter()
            context = format_context(chunks)
            if len(context) > EVIDENCE_CAP:
                raise ValueError(f"Evidence cap exceeded for {row['id']} / {mode}")
            error = None
            try:
                result = pipeline.answer_from_chunks(row["question"], chunks)
            except httpx.HTTPError as exc:
                result = None
                error = str(exc)
            end = perf_counter()
            if prior and [c.chunk_id for c in chunks] != [
                c["chunk_id"] for c in prior[row["id"]][mode][:TOP_K]
            ]:
                raise ValueError(f"Ranking drift for {row['id']} / {mode}")
            answer = result.answer if result else ""
            return {
                "id": row["id"], "mode": mode, "answerable": row["answerable"],
                "answer": answer, "error": error,
                "context": context, "prompt": build_user_prompt(row["question"], chunks),
                "citations": [int(n) for n in re.findall(r"\[(\d+)\]", answer)],
                "ranking": [c.model_dump() for c in chunks],
                "search_ms": (retrieved - start) * 1000, "total_ms": (end - start) * 1000,
                **generator.details,
            }

        for mode in MODES:
            warmup = request(dataset[0], mode)
            if warmup["error"]:
                raise RuntimeError(f"Warm-up failed: {warmup['error']}")
        with trace.open("a" if trace.exists() else "x", encoding="utf-8") as file:
            for sweep, idx, row, mode in schedule[len(completed):]:
                item = request(row, mode)
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
                file.flush()
                print(f"{sweep + 1}/4 {idx + 1}/{len(dataset)} {mode}: {item['total_ms']:.0f} ms",
                      flush=True)


if __name__ == "__main__":
    main()
