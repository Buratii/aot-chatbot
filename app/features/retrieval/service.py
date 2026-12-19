import logging

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models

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

    async def create_embeddings(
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

    async def search(
        self,
        query: str,
        query_filter: models.Filter | None = None
    ) -> list[models.ScoredPoint]:
        embedding = await self.create_embeddings(query)

        response = await self.qdrant_client.query_points(
            collection_name=settings.qdrant_collection,
            query=embedding,
            limit=settings.retrieval_top_k,
            score_threshold=settings.retrieval_score_threshold,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=False,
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

  