import asyncio
import logging

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.features.retrieval.service import RetrievalService
from app.features.rag.service import RAGService

logging.basicConfig(level=logging.INFO)

async def main() -> None:
    async with AsyncOpenAI(
        api_key=settings.openai_api_key,
    ) as openai_client:

        qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url,
        )

        try:
            retrieval_service = RetrievalService(
                openai_client=openai_client,
                qdrant_client=qdrant_client
            )

            rag_service = RAGService(
                openai_client=openai_client,
                retrieval_service=retrieval_service
            )

            while True:
                query = input("\nQuestion: ").strip()

                if query.lower() == "exit":
                    break

                if not query:
                    continue

                result = await rag_service.answer(query)

                print("\n--- RAG Result ---")
                print(
                    result.model_dump_json(indent=2)
                )

        finally:
            await qdrant_client.close()

if __name__ == "__main__":
    asyncio.run(main())