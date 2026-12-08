"""Compare dense, BM25 and RRF over the frozen Qdrant dev collection."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import build_pipeline, load_dataset, load_eval_configs, match_evidence

from ragdoc.config import get_settings
from ragdoc.retrieval import (
    BM25_B,
    BM25_K1,
    RRF_POOL_SIZE,
    RRF_RANK_CONSTANT,
    reciprocal_rank_fusion,
)

KS = (4, 10, 20)
METHODS = ("dense", "bm25", "rrf")
DATA = Path("data/eval/qdrant_v2")
BASELINE = Path("eval_results/qdrant_v2/dense")
DENSE_DIAGNOSTIC = BASELINE.with_name("dense_diagnostic") / "top20.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage(rows: list[dict], method: str, k: int) -> dict:
    hits = [
        [any(rank <= k for rank in e["ranks"][method]) for e in row["evidence"]]
        for row in rows if row["answerable"]
    ]
    return {
        "evidence_found": sum(sum(items) for items in hits),
        "evidence_total": sum(map(len, hits)),
        "questions_fully_covered": sum(all(items) for items in hits),
        "answerable_questions": len(hits),
    }


def gains_and_losses(
    rows: list[dict], k: int, baseline: str = "dense", variant: str = "rrf",
) -> dict:
    result: dict[str, list] = {"gained_full": [], "lost_full": [], "changed_spans": []}
    for row in rows:
        if not row["evidence"]:
            continue
        covered = {
            method: {
                i for i, e in enumerate(row["evidence"], 1)
                if any(rank <= k for rank in e["ranks"][method])
            }
            for method in (baseline, variant)
        }
        before, after = covered[baseline], covered[variant]
        if before == after:
            continue
        result["changed_spans"].append({
            "id": row["id"], "gained": sorted(after - before), "lost": sorted(before - after),
        })
        n = len(row["evidence"])
        if len(before) < n == len(after):
            result["gained_full"].append(row["id"])
        elif len(after) < n == len(before):
            result["lost_full"].append(row["id"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=BASELINE.with_name("retrieval_comparison"),
    )
    args = parser.parse_args()
    if args.results_dir.resolve() == BASELINE.resolve():
        parser.error("--results-dir must be separate from the dense baseline")
    before = {p.name: sha256(p) for p in BASELINE.iterdir() if p.is_file()}
    manifest = json.loads((BASELINE / "run_manifest.json").read_text())
    cfg_path, dev_path = Path(manifest["config"]), DATA / "dev.jsonl"
    if sha256(cfg_path) != manifest["config_sha256"]:
        raise ValueError("Dense baseline configuration has changed")
    if sha256(dev_path) != manifest["dataset_sha256"]:
        raise ValueError("Dev dataset has changed")
    corpus = DATA / "corpus"
    if {
        str(p.relative_to(corpus)): sha256(p) for p in sorted(corpus.rglob("*.md"))
    } != manifest["corpus_sha256"]:
        raise ValueError("Corpus snapshot has changed")

    cfg, = load_eval_configs([cfg_path])
    settings = get_settings()
    pipeline = build_pipeline(settings, cfg)
    if (
        pipeline.store.collection != manifest["collection"]
        or pipeline.store.count() != manifest["chunks"]
        or settings.embedding_device.lower() != manifest["embedder"]["device"].lower()
    ):
        raise ValueError("Run against the original dense collection and embedding device")
    prior = json.loads(DENSE_DIAGNOSTIC.read_text())
    rows = []
    added_evidence = []
    for item, original in zip(load_dataset(dev_path), prior, strict=True):
        question = item["question"]
        dense = pipeline.retrieve(question, RRF_POOL_SIZE)
        if item["id"] != original["id"] or [c.chunk_id for c in dense] != [
            c["chunk_id"] for c in original["ranking"]
        ]:
            raise ValueError(f"Dense ranking differs from baseline for {item['id']}")
        lexical = pipeline.retrieve_bm25(question, RRF_POOL_SIZE)
        rrf = reciprocal_rank_fusion(dense, lexical, RRF_POOL_SIZE)
        rankings = dict(zip(METHODS, (dense, lexical, rrf), strict=True))
        dense_ids = {c.chunk_id for c in dense}
        lexical_only = [c.chunk_id for c in lexical if c.chunk_id not in dense_ids]
        rrf_ids = {c.chunk_id for c in rrf}
        evidence = []
        for i, span in enumerate(item["evidence"], 1):
            ranks = {method: match_evidence(span, chunks) for method, chunks in rankings.items()}
            evidence.append({
                **span,
                "ranks": ranks,
                "in_union": bool(ranks["dense"] or ranks["bm25"]),
            })
            if ranks["bm25"] and not ranks["dense"]:
                added_evidence.append({
                    "id": item["id"], "question": question, "evidence": i, **span,
                    "bm25_ranks": ranks["bm25"],
                    "bm25_chunk_ids": [lexical[rank - 1].chunk_id for rank in ranks["bm25"]],
                    "rrf_ranks": ranks["rrf"],
                })
        rows.append({
            **item, "evidence": evidence,
            "rankings": {
                method: [{"rank": i, **c.model_dump()} for i, c in enumerate(chunks, 1)]
                for method, chunks in rankings.items()
            },
            "union_size": len(dense_ids) + len(lexical_only),
            "bm25_only_chunk_ids": lexical_only,
            "bm25_only_surviving_rrf_chunk_ids": [cid for cid in lexical_only if cid in rrf_ids],
        })

    groups = {"all": rows} | {
        kind: [row for row in rows if row["type"] == kind]
        for kind in sorted({row["type"] for row in rows})
    }
    summary = {
        "corpus_revision": manifest["corpus_revision"],
        "dataset_sha256": manifest["dataset_sha256"],
        "collection": pipeline.store.collection,
        "chunks": manifest["chunks"],
        "queries": len(rows),
        "rrf": {"per_branch": RRF_POOL_SIZE, "rank_constant": RRF_RANK_CONSTANT},
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "coverage": {
            method: {
                kind: {k: coverage(group, method, k) for k in KS}
                for kind, group in groups.items()
            }
            for method in METHODS
        },
        "rrf_vs_dense": {k: gains_and_losses(rows, k) for k in KS},
        "union_coverage": {
            "evidence_found": sum(e["in_union"] for row in rows for e in row["evidence"]),
            "questions_fully_covered": sum(
                all(e["in_union"] for e in row["evidence"])
                for row in rows if row["answerable"]
            ),
        },
        "bm25_added_to_union": added_evidence,
    }
    if before != {p.name: sha256(p) for p in BASELINE.iterdir() if p.is_file()}:
        raise RuntimeError("The baseline artifacts changed during the comparison")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("rankings.json", rows)):
        (args.results_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(f"Compared {len(rows)} dev questions. Results: {args.results_dir}")


if __name__ == "__main__":
    main()
