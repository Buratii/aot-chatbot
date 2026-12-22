from typing import Literal

from pydantic import BaseModel, Field
from app.features.rag.schemas import RetrievedSource

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(
        min_length=1,
        max_length=10000,
    )

class ChatRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    user_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    message: str = Field(
        min_length=1,
        max_length=2000,
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=10,
    )

class ChatResponse(BaseModel):
    message: str
    sources: list[RetrievedSource] = Field(
        default_factory=list
    )