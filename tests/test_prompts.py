"""Tests for prompt/context construction — citation numbering must be stable."""

from ragdoc.prompts import SYSTEM_PROMPT, build_user_prompt, format_context
from ragdoc.schemas import ScoredChunk


def make_chunk(i: int, page: int | None = None) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"c{i}",
        doc_id="d1",
        source="policy.pdf",
        page=page,
        text=f"Chunk text {i}",
        score=0.9 - i * 0.1,
    )


def test_context_blocks_are_numbered_from_one() -> None:
    ctx = format_context([make_chunk(1, page=2), make_chunk(2)])
    assert "[1] (policy.pdf, page 2)" in ctx
    assert "[2] (policy.pdf)" in ctx  # no page -> no page suffix


def test_user_prompt_contains_question_and_context() -> None:
    prompt = build_user_prompt("Какой лимит?", [make_chunk(1)])
    assert "Какой лимит?" in prompt
    assert "Chunk text 1" in prompt
    assert prompt.index("Chunk text 1") < prompt.index("Какой лимит?")  # context first


def test_system_prompt_demands_citations_and_grounding() -> None:
    assert "ONLY" in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT
