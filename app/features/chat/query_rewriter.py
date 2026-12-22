import json
import logging

from openai import AsyncOpenAI
from langfuse import observe

from app.core.config import settings
from app.features.chat.prompts import QUERY_REWRITER_PROMPT
from app.features.chat.schemas import ChatMessage


logger = logging.getLogger(__name__)

class QueryRewriter:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
    ) -> None:
        self.openai_client = openai_client

    @observe(
    name="query-rewriter",
    capture_input=False,
    capture_output=True,
    )
    async def rewrite(
        self,
        message: str,
        history: list[ChatMessage]
    ) -> str:
        
        if not history:
            return message

        recent_history = history[-6:]

        user_input = json.dumps(
            {
                "history": [
                    item.model_dump()
                    for item in recent_history
                ],
                "question": message,
            },
            ensure_ascii=False,
            indent=2
        )

        response = await self.openai_client.responses.create(
            model=settings.openai_model,
            instructions=QUERY_REWRITER_PROMPT,
            input=user_input,
            max_output_tokens=1000,
        )

        logger.info(
            "Query rewriting completed | status=%s | usage=%s",
            response.status,
            response.usage,
        )

        if response.status != "completed":
            raise RuntimeError(
                "Query rewriting did not complete."
            )

        rewritten_query = response.output_text.strip()

        if not rewritten_query:
            raise RuntimeError(
                "Query rewriter returned an empty query."
            )

        return rewritten_query