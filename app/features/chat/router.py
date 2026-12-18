from fastapi import APIRouter

from app.features.chat.schemas import ChatRequest, ChatResponse
from app.features.chat.service import chat_service

router = APIRouter(
    prefix="/chat",
    tags=["chat"]
)

@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:  
    message = await chat_service.chat(
        message=request.message,
        history=request.history
    )

    return ChatResponse(message=message)