import asyncio
import logging

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langfuse.openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from dotenv import load_dotenv
from langfuse import get_client

from app.core.config import settings
from app.features.chat.service import ChatService
from app.features.chat.query_rewriter import QueryRewriter
from app.features.rag.service import RAGService
from app.features.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(
    app:FastAPI,
) -> AsyncGenerator[None]:

    load_dotenv()

    langfuse = get_client()

    try:
        async with AsyncOpenAI(
            api_key=settings.openai_api_key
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

                query_rewriter = QueryRewriter(
                    openai_client=openai_client
                )

                chat_service = ChatService(
                    rag_service=rag_service,
                    query_rewriter=query_rewriter
                )

                app.state.chat_service = chat_service

                logger.info("Application services initialized")

                yield

            finally:
                await qdrant_client.close()

    finally:
        await asyncio.to_thread(langfuse.flush)

    logger.info("Application resources released")