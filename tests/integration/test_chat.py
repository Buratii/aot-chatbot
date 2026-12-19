from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models

from app.features.chat.dependencies import get_chat_service
from app.features.chat.query_rewriter import QueryRewriter
from app.features.chat.router import router
from app.features.chat.service import ChatService
from app.features.rag.service import RAGService
from app.features.retrieval.service import RetrievalService

def make_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        status="completed",
        output_text=text,
        usage=None,
        incomplete_details=None,
    )

def make_point() -> models.ScoredPoint:
    return models.ScoredPoint(
        id=1,
        version=0,
        score=0.7091,
        payload={
            "chunk_id": "erwin-smith-3",
            "title": "Erwin Smith",
            "section": "Motivações",
            "path": "data/knowledge/characters/erwin-smith.md",
            "content": "Erwin desejava descobrir a verdade.",
        },
    )

@pytest.fixture
def chat_client():
    openai_client = Mock(spec=AsyncOpenAI)

    openai_client.embeddings = Mock(
        create=AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(
                        embedding=[0.1, 0.2]
                    )
                ],
                usage=None,
            )
        )
    )

    openai_client.responses = Mock(
        create=AsyncMock(
            return_value=make_response(
                "Erwin desejava descobrir a verdade. [1]"
            )
        )
    )

    qdrant_client = Mock(spec=AsyncQdrantClient)

    qdrant_client.query_points = AsyncMock(
        return_value=SimpleNamespace(
            points=[make_point()]
        )
    )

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

    app = FastAPI()
    app.include_router(router)

    app.dependency_overrides[get_chat_service] = (
        lambda: chat_service
    )

    with TestClient(app) as client:
        yield client, openai_client, qdrant_client

def test_chat_without_history(chat_client):
    client, openai_client, qdrant_client = chat_client

    response = client.post(
        "/chat",
        json={
            "message": "Qual era a motivação de Erwin?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == (
        "Erwin desejava descobrir a verdade. [1]"
    )

    assert len(data["sources"]) == 1

    assert data["sources"][0]["reference"] == 1
    
    assert data["sources"][0]["chunk_id"] == "erwin-smith-3"

    openai_client.embeddings.create.assert_awaited_once()
    openai_client.responses.create.assert_awaited_once()
    qdrant_client.query_points.assert_awaited_once()

def test_chat_with_history(chat_client):
    client, openai_client, _ = chat_client

    rewritten_query = (
        "Qual era a motivação de Erwin Smith?"
    )

    openai_client.responses.create.side_effect = [
        make_response(rewritten_query),
        make_response("Erwin desejava descobrir a verdade. [1]")
    ]

    response = client.post(
        "/chat",
        json={
            "message": "Qual era a motivação dele?",
            "history": [
                {
                    "role": "user",
                    "content": "Quem era Erwin Smith?",
                },
                {
                    "role": "assistant",
                    "content": "Erwin era um comandante.",
                },
            ],
        },
    )

    assert response.status_code == 200

    assert openai_client.responses.create.await_count == 2

    embedding_call = (
        openai_client.embeddings.create.await_args
    )

    assert embedding_call.kwargs["input"] == rewritten_query

    generation_call = (
        openai_client.responses.create.await_args_list[1]
    )

    assert "Qual era a motivação dele?" in (
        generation_call.kwargs["input"]
    )

def test_chat_without_context(chat_client):
    client, openai_client, qdrant_client = chat_client

    qdrant_client.query_points.return_value = (
        SimpleNamespace(points=[])
    )

    response = client.post(
        "/chat",
        json={
            "message": "Como criar uma API em NestJS?"
        }
    )

    assert response.status_code == 200

    assert response.json() == {
        "message": (
            "Não encontrei informações relevantes "
            "na base de conhecimento."
        ),
        "sources": [],
    }

    openai_client.embeddings.create.assert_awaited_once()

    openai_client.responses.create.assert_not_awaited()

def test_chat_with_invalid_citation(chat_client):
    client, openai_client, _ = chat_client

    openai_client.responses.create.return_value = (
        make_response(
            "Erwin desejava descobrir a verdade. [7]"
        )
    )

    response = client.post(
        "/chat",
        json={
            "message": "Qual era a motivação de Erwin?"
        },
    )

    assert response.status_code == 200

    assert response.json() == {
        "message": (
            "Não foi possível validar as referências "
            "da resposta gerada."
        ),
        "sources": [],
    }

    openai_client.responses.create.assert_awaited_once()

def test_chat_with_empty_message(chat_client):
    client, openai_client, qdrant_client = chat_client

    response = client.post(
        "/chat",
        json={"message": ""},
    )

    assert response.status_code == 422

    openai_client.embeddings.create.assert_not_awaited()
    openai_client.responses.create.assert_not_awaited()
    qdrant_client.query_points.assert_not_awaited()
    