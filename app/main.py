import logging

from fastapi import FastAPI

from app.features.chat.router import router as chat_router
from app.core.lifespan import lifespan

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx2").setLevel(logging.WARNING)

app = FastAPI(
    title="AOT Chatbot",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(chat_router)

@app.get("/health")
async def health():
    return {"status": "ok"}