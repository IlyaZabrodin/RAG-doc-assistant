"""Prompt construction for grounded, citable answers.

The context is rendered as numbered blocks ``[1] .. [n]`` and the model
is instructed to cite those numbers. The numbers map 1:1 to the
``sources`` array in the API response, so the UI can link citations.
"""

from ragdoc.schemas import ScoredChunk

SYSTEM_PROMPT = """\
You are a precise assistant that answers questions using ONLY the provided context.

Rules:
1. Base your answer strictly on the context blocks below. Do not use outside knowledge.
2. Cite sources inline using bracketed numbers matching the context blocks, e.g. [1] or [2][3].
3. If the context does not contain the answer, say you cannot find it in the \
provided documents — do not guess.
4. Answer in the same language as the question.
5. Be concise and factual.
"""


def format_context(chunks: list[ScoredChunk]) -> str:
    """Render retrieved chunks as numbered, source-attributed blocks."""
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        location = chunk.source if chunk.page is None else f"{chunk.source}, page {chunk.page}"
        blocks.append(f"[{i}] ({location})\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    """Assemble the final user message: context first, then the question."""
    return (
        f"Context:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with [n] citations):"
    )
