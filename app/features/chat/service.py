import logging

from langfuse import get_client, observe, propagate_attributes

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

    @observe(
        name="chat",
        capture_input=False,
        capture_output=False,
    )
    async def chat(
        self,
        message: str,
        history: list[ChatMessage],
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> ChatResponse:
        
        langfuse = get_client()

        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
        ):

            langfuse.update_current_span(
                input={
                    "message": message,
                    "history_count": len(history),
                },
            )
        
            rewritten_query = await self.query_rewriter.rewrite(
                message=message,
                history=history
            )
            
            result = await self.rag_service.answer(
                query=message,
                retrieval_query=rewritten_query
            )

            langfuse.update_current_span(
                output={
                    "message": result.answer,
                    "sources_count": len(result.sources),
                },
            )

            return ChatResponse(
                message=result.answer,
                sources=result.sources,
            )