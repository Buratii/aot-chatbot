import logging

from app.features.chat.schemas import ChatMessage, ChatResponse
from app.features.chat.query_rewriter import QueryRewriter
from app.features.rag.service import RAGService

logger = logging.getLogger(__name__)

class ChatService:
    def __init__(
            self,
            rag_service: RAGService,
            query_rewriter: QueryRewriter,
        ) -> None:
        self.rag_service = rag_service
        self.query_rewriter = query_rewriter

    async def chat(
        self,
        message: str,
        history: list[ChatMessage],
    ) -> ChatResponse:
        rewritten_query = await self.query_rewriter.rewrite(
            message=message,
            history=history
        )
        
        result = await self.rag_service.answer(
            query=message,
            retrieval_query=rewritten_query
        )

        return ChatResponse(
            message=result.answer,
            sources=result.sources,
        )