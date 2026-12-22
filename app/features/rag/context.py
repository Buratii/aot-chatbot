import json

from qdrant_client import models
from langfuse import observe

from app.features.rag.schemas import RetrievedSource

def build_sources(
    results: list[models.ScoredPoint],
) -> list[RetrievedSource]:
    sources = []

    for index, result in enumerate(results, start=1):
        payload = result.payload or {}

        source = RetrievedSource(
            reference=index,
            chunk_id=payload["chunk_id"],
            title=payload["title"],
            section=payload["section"],
            source=payload["path"],
            content=payload["content"],
            score=result.score,
        )

        sources.append(source)

    return sources

@observe(
    name="context-builder",
    capture_input=False,
    capture_output=False,
)
def build_context(
    sources: list[RetrievedSource],
) -> str:
    return json.dumps(
        [
            source.model_dump(exclude={"score"})
            for source in sources
        ],
        ensure_ascii=False,
        indent=2
    )