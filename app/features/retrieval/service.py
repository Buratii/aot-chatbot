import logging

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models
from langfuse import observe, get_client

from app.core.config import settings

logger = logging.getLogger(__name__)

class RetrievalService:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
        qdrant_client: AsyncQdrantClient
    ) -> None:
        self.openai_client = openai_client
        self.qdrant_client = qdrant_client

    @observe(
        name="create-embedding",
        capture_output=False,
    )
    async def create_embedding(
        self,
        text: str
    ) -> list[float]:
        response = await self.openai_client.embeddings.create(
            model=settings.openai_embedding_model,
            input=text
        )

        logger.info(
            "Embedding generated | usage=%s",
            response.usage
        )

        return response.data[0].embedding

    @observe(
        name="retrieval",
        as_type="retriever",
        capture_output=False,
    )
    async def search(
        self,
        query: str,
        query_filter: models.Filter | None = None
    ) -> list[models.ScoredPoint]:
        langfuse = get_client()

        embedding = await self.create_embedding(query)

        with langfuse.start_as_current_observation(
            as_type="span",
            name="qdrant-search",
            input={
                "collection": settings.qdrant_collection,
                "top_k": settings.retrieval_top_k,
                "score_threshold": settings.retrieval_score_threshold,
                "filter": (
                    query_filter.model_dump(exclude_none=True)
                    if query_filter
                    else None
                ),
            },
        ) as span:

            response = await self.qdrant_client.query_points(
                collection_name=settings.qdrant_collection,
                query=embedding,
                limit=settings.retrieval_top_k,
                score_threshold=settings.retrieval_score_threshold,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )

            span.update(
                output={
                    "chunks_count": len(response.points),
                    "results": [
                        {
                            "chunk_id": (point.payload or {}).get(
                                "chunk_id"
                            ),
                            "section": (point.payload or {}).get(
                                "section"
                            ),
                            "score": point.score,
                        }
                        for point in response.points
                    ],
                },
            )
            
        logger.info(
            "Retrieval completed | chunks=%s | top_k=%s "
            "| score_threshold=%s | scores=%s",
            len(response.points),
            settings.retrieval_top_k,
            settings.retrieval_score_threshold,
            [round(point.score, 4) for point in response.points],
        )

        return response.points

  