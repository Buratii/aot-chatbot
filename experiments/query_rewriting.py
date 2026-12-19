import asyncio
import logging

from openai import AsyncOpenAI

from app.core.config import settings
from app.features.chat.schemas import ChatMessage
from app.features.chat.query_rewriter import QueryRewriter


logging.basicConfig(level=logging.INFO)

async def  main() -> None:
    async with AsyncOpenAI(
        api_key=settings.openai_api_key,
    ) as openai_client:

        rewriter = QueryRewriter(
            openai_client=openai_client,
        )

        history = [
            ChatMessage(
                role="user",
                content="Quem era Erwin Smith?",
            ),
             ChatMessage(
                role="assistant",
                content=(
                    "Erwin Smith foi o 13º comandante "
                    "da Tropa de Exploração."
                ),
            ),
        ]

        queries = [
            "Qual era a principal motivação dele?",
            "Por que ele sentia culpa?",
            "O que aconteceu com o pai dele?",
            "Quem era Levi Ackerman?",
            "Como criar uma API em NestJS?",
        ]

        for query in queries:
            rewritten = await rewriter.rewrite(
                message=query,
                history=history,
            )

            print("\nOriginal:", query)
            print("Rewritten:", rewritten)

        print("\n--- Without history ---")

        result = await rewriter.rewrite(
            message="Quem era Erwin Smith?",
            history=[],
        )

        print("Rewritten:", result)


if __name__ == "__main__":
    asyncio.run(main())
