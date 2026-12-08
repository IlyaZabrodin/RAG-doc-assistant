import json
import sys
from pathlib import Path

import pytest


def test_scorer_rejects_complete_counts_for_wrong_questions(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_e2e_dev as score

    questions = score.read_jsonl(score.DATA / "test.jsonl")
    rows = [{"id": q["id"], "mode": mode, "answerable": q["answerable"]}
            for q in questions for mode in score.MODES]
    rows[0]["id"] = "alien-question"
    directory = tmp_path / "e2e_test"
    directory.mkdir()
    for name in ("answers.jsonl", "manual_judgments.jsonl"):
        (directory / name).write_text("\n".join(map(json.dumps, rows)))

    monkeypatch.setattr(score, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["score_e2e_dev.py", "--split", "test"])
    with pytest.raises(ValueError, match="Every question and mode"):
        score.main()


@pytest.mark.parametrize("times,p50", [([], None), ([3.5], 3.5)])
def test_scorer_handles_fewer_than_two_successful_requests(monkeypatch, times, p50):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_e2e_dev import summarize

    rows = [{"answerable": False, "grade": "E", "error": "backend unavailable"}]
    rows.extend({"answerable": False, "grade": "R", "error": None, "total_ms": t} for t in times)
    assert summarize(rows)["latency_ms"] == {"n": len(times), "p50": p50, "p95": p50}
