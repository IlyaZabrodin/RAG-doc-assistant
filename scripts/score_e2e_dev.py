"""Aggregate manual judgments and end-to-end timings from the local trace."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from run_e2e_dev import DATA, MODES, ROOT

CODES = {
    "F+": ("full", "supported"), "F-": ("full", "unsupported"),
    "P+": ("partial", "supported"), "P-": ("partial", "unsupported"),
    "I+": ("incorrect", "supported"), "I-": ("incorrect", "unsupported"),
    "R": ("refusal", "not_applicable"), "E": ("backend_error", "not_applicable"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    unknown = [row for row in rows if not row["answerable"]]
    times = [row["total_ms"] for row in rows if not row["error"]]
    return {
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unknown),
        "full_and_supported": sum(r["grade"] == "F+" for r in answerable),
        "full": sum(r["answer_grade"] == "full" for r in answerable),
        "supported": sum(r["citation_grade"] == "supported" for r in answerable),
        "false_refusals": sum(r["grade"] == "R" for r in answerable),
        "correct_refusals": sum(r["grade"] == "R" for r in unknown),
        "backend_errors": sum(bool(r["error"]) for r in rows),
        "output_limit_hits": sum(r.get("done_reason") == "length" for r in rows),
        "latency_ms": {
            "n": len(times), "p50": median(times) if times else None,
            "p95": quantiles(times, n=100, method="inclusive")[94]
            if len(times) > 1 else next(iter(times), None),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    output = ROOT / f"e2e_{args.split}"
    trace = read_jsonl(output / "answers.jsonl")
    manual = read_jsonl(output / "manual_judgments.jsonl")
    questions = read_jsonl(DATA / f"{args.split}.jsonl")
    answerability = {q["id"]: q["answerable"] for q in questions}
    expected = {(qid, mode) for qid in answerability for mode in MODES}
    keyed = {(r["id"], r["mode"]): r for r in manual}
    n = 53 if args.split == "dev" else 27
    if (
        len(questions) != n or len(answerability) != n
        or len(trace) != len(expected) or len(manual) != len(expected)
        or {(r["id"], r["mode"]) for r in trace} != expected or set(keyed) != expected
        or any(r["answerable"] != answerability[r["id"]] for r in trace)
    ):
        raise ValueError("Every question and mode must have one manual judgment")
    paired = {}
    for row in trace:
        judgment = keyed[row["id"], row["mode"]]
        grade = judgment["grade"]
        a, c = CODES[grade]
        if bool(row["error"]) != (grade == "E"):
            raise ValueError(f"Backend error mislabeled: {row['id']} / {row['mode']}")
        if c == "supported" and (
            not row["citations"] or not all(1 <= i <= len(row["ranking"]) for i in row["citations"])
        ):
            raise ValueError(f"Supported judgment without valid citations: {row['id']}")
        row.update(grade=grade, answer_grade=a, citation_grade=c, note=judgment.get("note", ""))
        if row["mode"] in ("rrf", "minilm"):
            paired.setdefault(row["id"], {})[row["mode"]] = row

    if args.split == "dev":
        changes = json.loads((ROOT / "reranker_comparison" / "summary.json").read_text())
        changes = changes["reranked_vs_rrf"]
        pairs = {
            label: [{"id": qid, **paired[qid]} for qid in ids]
            for label, ids in (
                ("retrieval_gains", changes["gained_full"]),
                ("retrieval_losses", changes["lost_full"]),
            )
        }
    else:
        rows = []
        for qid, pair in sorted(paired.items()):
            goal = "F+" if pair["rrf"]["answerable"] else "R"
            before, after = pair["rrf"]["grade"] == goal, pair["minilm"]["grade"] == goal
            change = "unchanged" if before == after else ("improved" if after else "worsened")
            rows.append({"id": qid, "change": change, **pair})
        pairs = {"counts": dict(Counter(r["change"] for r in rows)), "questions": rows}
    summary = {mode: summarize([r for r in trace if r["mode"] == mode]) for mode in MODES}
    for path, data in (("summary.json", summary), ("paired_answers.json", pairs)):
        (output / path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
