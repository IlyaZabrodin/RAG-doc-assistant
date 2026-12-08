"""Compare a cross-encoder against the frozen dev retrieval results at k=4."""

import json
import platform
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import httpx
import torch
from compare_retrieval import BASELINE, DATA, METHODS, coverage, gains_and_losses, sha256
from evaluate import load_dataset, load_eval_configs, match_evidence

from ragdoc.config import get_settings
from ragdoc.pipeline import RAGPipeline
from ragdoc.reranker import RERANKER_BATCH_SIZE, RERANKER_MAX_LENGTH
from ragdoc.retrieval import BM25_B, BM25_K1, RRF_POOL_SIZE, RRF_RANK_CONSTANT

PRIOR = BASELINE.with_name("retrieval_comparison")
OUTPUT = BASELINE.with_name("reranker_comparison")
CONFIG = Path("configs/eval/qdrant_v2/reranked.yaml")
TOP_K = 4
WARMUP = 3


def retrieve_and_time(pipeline: RAGPipeline, question: str) -> tuple[dict, dict]:
    if pipeline.reranker is None:
        raise ValueError("This benchmark requires a configured reranker")
    start = perf_counter()
    dense = pipeline.retrieve_dense(question, TOP_K)
    dense_end = perf_counter()
    bm25 = pipeline.retrieve_bm25(question, TOP_K)
    bm25_end = perf_counter()
    pool = pipeline.retrieve_rrf(question, RRF_POOL_SIZE)
    rrf_end = perf_counter()
    reranked = pipeline.reranker.rank(question, pool)
    final = reranked[:TOP_K]
    rerank_end = perf_counter()
    return {
        "dense": dense, "bm25": bm25, "rrf": pool, "reranked": reranked, "final": final,
    }, {
        "dense": (dense_end - start) * 1000,
        "bm25": (bm25_end - dense_end) * 1000,
        "rrf": (rrf_end - bm25_end) * 1000,
        "reranker": (rerank_end - rrf_end) * 1000,
        "rrf_plus_reranker": (rerank_end - bm25_end) * 1000,
    }


def main() -> None:
    frozen = {
        p: sha256(p) for directory in (BASELINE, PRIOR) for p in directory.iterdir() if p.is_file()
    }
    manifest = json.loads((BASELINE / "run_manifest.json").read_text())
    dev_path = DATA / "dev.jsonl"
    prior = json.loads((PRIOR / "summary.json").read_text())
    if sha256(dev_path) != manifest["dataset_sha256"] or (
        prior["dataset_sha256"] != manifest["dataset_sha256"]
        or prior["corpus_revision"] != manifest["corpus_revision"]
        or prior["rrf"] != {"per_branch": RRF_POOL_SIZE, "rank_constant": RRF_RANK_CONSTANT}
        or prior["bm25"] != {"k1": BM25_K1, "b": BM25_B}
    ):
        raise ValueError("Dev dataset or frozen retrieval settings differ from baseline")
    corpus = DATA / "corpus"
    if {
        str(p.relative_to(corpus)): sha256(p) for p in sorted(corpus.rglob("*.md"))
    } != manifest["corpus_sha256"]:
        raise ValueError("Corpus snapshot has changed")
    cfg, = load_eval_configs([CONFIG])
    dense_cfg, = load_eval_configs([Path(manifest["config"])])
    if (
        cfg.chunk_size, cfg.chunk_overlap, cfg.embedding_model, cfg.top_k
    ) != (
        dense_cfg.chunk_size, dense_cfg.chunk_overlap, dense_cfg.embedding_model, TOP_K
    ):
        raise ValueError("Reranked and dense configs must share the same chunks, embedder and k")
    settings = get_settings()
    qdrant = httpx.get(settings.qdrant_url).raise_for_status().json()
    if (
        qdrant["version"] != manifest["qdrant"]
        or settings.embedding_device.lower() != manifest["embedder"]["device"].lower()
    ):
        raise ValueError("Use the original Qdrant version and embedding device")
    pipeline = RAGPipeline.from_settings(settings.model_copy(update={
        "retrieval_mode": cfg.retrieval_mode, "top_k": cfg.top_k,
        "embedding_model": cfg.embedding_model, "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap, "reranker_model": cfg.reranker_model,
        "reranker_revision": cfg.reranker_revision,
    }), collection=manifest["collection"])
    if pipeline.store.count() != manifest["chunks"]:
        raise ValueError("The frozen collection has changed")

    dev = load_dataset(dev_path)
    previous = json.loads((PRIOR / "rankings.json").read_text())
    for row in dev[:WARMUP]:
        retrieve_and_time(pipeline, row["question"])
    rows = []
    for row, old in zip(dev, previous, strict=True):
        if (row["id"], row["question"]) != (old["id"], old["question"]):
            raise ValueError("Frozen ranking and dev row do not correspond")
        rankings, times = retrieve_and_time(pipeline, row["question"])
        for mode in METHODS:
            current = rankings[mode]
            expected = old["rankings"][mode][:len(current)]
            current_key = [(c.chunk_id, c.source, c.page, c.text) for c in current]
            expected_key = [(c["chunk_id"], c["source"], c["page"], c["text"]) for c in expected]
            if current_key != expected_key:
                raise ValueError(f"{mode} results differ for {row['id']}")
        if {c.chunk_id for c in rankings["rrf"]} != {c.chunk_id for c in rankings["reranked"]}:
            raise ValueError(f"The reranker changed the candidate set for {row['id']}")
        rows.append({
            **row, "latency_ms": times,
            "evidence": [
                {**e, "ranks": {
                    **{mode: match_evidence(e, rankings[mode][:TOP_K]) for mode in METHODS},
                    "reranked": match_evidence(e, rankings["reranked"]),
                }}
                for e in row["evidence"]
            ],
            "candidate_ids": [c.chunk_id for c in rankings["rrf"]],
            "reranked": [
                {"rank": rank, **c.model_dump()} for rank, c in enumerate(rankings["reranked"], 1)
            ],
        })

    groups = {"all": rows} | {
        kind: [row for row in rows if row["type"] == kind]
        for kind in sorted({row["type"] for row in rows})
    }
    metrics = {
        mode: {kind: coverage(group, mode, TOP_K) for kind, group in groups.items()}
        for mode in (*METHODS, "reranked")
    }
    if any(metrics[mode][kind] != prior["coverage"][mode][kind]["4"]
           for mode in METHODS for kind in groups):
        raise ValueError("Baseline metrics at k=4 have changed")
    if any(sha256(path) != digest for path, digest in frozen.items()):
        raise RuntimeError("The input artifacts changed during the benchmark")

    latency = {}
    for stage in rows[0]["latency_ms"]:
        values = [row["latency_ms"][stage] for row in rows]
        latency[stage] = {
            "p50": median(values), "p95": quantiles(values, n=100, method="inclusive")[94],
        }
    summary = {
        "dataset_sha256": manifest["dataset_sha256"],
        "corpus_revision": manifest["corpus_revision"],
        "previous_rankings_sha256": frozen[PRIOR / "rankings.json"],
        "collection": manifest["collection"],
        "chunks": manifest["chunks"],
        "queries": len(rows),
        "warmup": WARMUP,
        "hardware": manifest["hardware"],
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform(),
        "device": settings.embedding_device,
        "torch_threads": torch.get_num_threads(),
        "reranker": {
            "model": cfg.reranker_model, "revision": cfg.reranker_revision,
            "max_length": RERANKER_MAX_LENGTH, "batch_size": RERANKER_BATCH_SIZE,
        },
        "coverage": metrics,
        "latency_ms": latency,
        "reranked_vs_rrf": gains_and_losses(rows, TOP_K, baseline="rrf", variant="reranked"),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("rankings.json", rows)):
        (OUTPUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(f"Compared {len(rows)} dev questions. Results: {OUTPUT}")


if __name__ == "__main__":
    main()
