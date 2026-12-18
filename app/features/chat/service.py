import logging

from openai import AsyncOpenAI
from openai.types.responses import ResponseInputParam

from app.core.config import settings
from app.features.chat.prompts import SYSTEM_PROMPT
from app.features.chat.schemas import ChatMessage

logger = logging.getLogger(__name__)

class ChatService:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key
        )

    async def chat(self, message: str, history: list[ChatMessage]) -> str:
        messages: ResponseInputParam = [
            {
                "role": item.role,
                "content": item.content
            }
            for item in history
        ]

        messages.append({
                "role": "user",
                "content": message
            })

        response = await self.client.responses.create(
            model=settings.openai_model,
            instructions=SYSTEM_PROMPT,
            input=messages,
            max_output_tokens=1000
        )

        logger.info(
            "LLM response | status=%s | usage=%s",
            response.status,
            response.usage
        )

        if response.status != "completed":
            raise RuntimeError(f"LLM response not completed: {response.incomplete_details}")
    

        if not response.output_text.strip():
            raise RuntimeError("LLM returned an empty response.")

        return response.output_text

chat_service = ChatService()