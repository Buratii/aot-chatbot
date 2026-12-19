import asyncio
import logging

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.features.retrieval.service import RetrievalService


logging.basicConfig(level=logging.INFO)

async def main() -> None:
    async with AsyncOpenAI(
        api_key=settings.openai_api_key,
    ) as openai_client:

        qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url,
        )

        try:
            service = RetrievalService(
                openai_client=openai_client,
                qdrant_client=qdrant_client
            )

            queries = [
                "Qual era a principal motivação de Erwin?",
                "O que aconteceu com o pai de Erwin?",
                "Como criar uma API em NestJS?",
            ]

            for query in queries:
                print(f"\nQuery: {query}")

                results = await service.search(query)

                print(f"Retrieved chunks: {len(results)}")

                for result in results:
                    payload = result.payload or {}

                    print(f"\nScore: {result.score:.4f}")
                    print(f"Section: {payload.get('section')}")
                    print(f"Chunk ID: {payload.get('chunk_id')}")

        finally:
            await qdrant_client.close()

if __name__ == "__main__":
    asyncio.run(main())