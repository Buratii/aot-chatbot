import asyncio
import logging

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.features.chat.schemas import ChatMessage
from app.features.chat.query_rewriter import QueryRewriter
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
            rewriter = QueryRewriter(openai_client)

            retrieval = RetrievalService(
                openai_client=openai_client,
                qdrant_client=qdrant_client
            )

            history = [
                ChatMessage(
                    role="user",
                    content="Quem era Erwin Smith?",
                ),
                ChatMessage(
                    role="assistant",
                    content="Erwin era o comandante da Tropa de Exploração.",
                ),
            ]

            queries = [
                "Qual era a principal motivação dele?",
                "Por que ele sentia culpa?",
                "O que aconteceu com o pai dele?",
            ]

            for query in queries:
                rewritten = await rewriter.rewrite(
                    message=query,
                    history=history
                )

                print(f"\nOriginal: {query}")
                print(f"Rewritten: {rewritten}")

                for label, search_query in [
                    ("Original", query),
                    ("Rewritten", rewritten),
                ]:
                    results = await retrieval.search(
                        search_query
                    )

                    print(f"\n--- {label} ---")
                    print(f"Chunks: {len(results)}")

                    for result in results:
                        payload = result.payload or {}

                        print(
                            f"Score: {result.score:.4f} | "
                            f"Section: {payload.get('section')}"
                        )

        finally:
            await qdrant_client.close()

if __name__ == "__main__":
    asyncio.run(main())