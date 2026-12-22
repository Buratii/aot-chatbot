from typing import Annotated

from fastapi import APIRouter, Depends

from app.features.chat.dependencies import get_chat_service
from app.features.chat.schemas import ChatRequest, ChatResponse
from app.features.chat.service import ChatService

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: Annotated[
        ChatService,
        Depends(get_chat_service)
    ]
) -> ChatResponse:  
    return await service.chat(
        message=request.message,
        history=request.history,
        session_id=request.session_id,
        user_id=request.user_id,
    )