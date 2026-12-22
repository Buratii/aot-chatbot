import logging

from openai import AsyncOpenAI
from langfuse import observe, get_client

from app.core.config import settings
from app.features.retrieval.service import RetrievalService

from app.features.rag.citations import validate_citations
from app.features.rag.context import build_context, build_sources
from app.features.rag.prompts import RAG_SYSTEM_PROMPT
from app.features.rag.schemas import RAGResult

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
        retrieval_service: RetrievalService
    ) -> None:
        self.openai_client = openai_client
        self.retrieval_service = retrieval_service

    async def generate_response(
        self,
        query: str,
        context: str,
        retrieval_query: str | None = None,
    ) -> str:
        user_input = f"""
Question:
{query}

Contextualized question:
{retrieval_query or query}

Retrieved knowledge:
{context}
"""
        response = await self.openai_client.responses.create(
            model=settings.openai_model,
            instructions=RAG_SYSTEM_PROMPT,
            input=user_input,
            max_output_tokens=1000,
        )

        logger.info(
            "Generation completed | status=%s | usage=%s",
            response.status,
            response.usage,
        )

        if response.status != "completed":
            raise RuntimeError(
                f"LLM response not completed: "
                f"{response.incomplete_details}"
            )

        if not response.output_text.strip():
            raise RuntimeError("LLM returned an empty response.")

        return response.output_text

    @observe(
        name="rag-pipeline",
        capture_input=True,
        capture_output=False,
    )
    async def answer(
        self, 
        query: str,
        retrieval_query: str | None = None
    ) -> RAGResult:
        langfuse = get_client()
        
        resolved_query = retrieval_query or query
        
        results = await self.retrieval_service.search(resolved_query)

        if not results:
            logger.info("RAG fallback | reason=no_context")

            langfuse.update_current_span(
                metadata={
                    "outcome": "no_context",
                    "retrieved_chunks": 0,
                },
            )

            return RAGResult(
                answer="Não encontrei informações relevantes "
                       "na base de conhecimento."
            )

        sources = build_sources(results)
        context = build_context(sources)

        answer = await self.generate_response(
            query=query,
            context=context,
            retrieval_query=resolved_query,
        )

        available_references = {
            source.reference for source in sources
        }

        validation = validate_citations(
            text=answer,
            available_references=available_references
        )

        logger.info(
            "Citation validation | %s",
            validation,
        )

        if not validation["all_citations_valid"]:
            logger.warning(
                "RAG fallback | reason=invalid_citations"
            )

            langfuse.update_current_span(
                level="WARNING",
                status_message="Invalid citations detected",
                metadata={
                    "outcome": "invalid_citations",
                    "invalid_citations": validation["invalid_citations"],
                    "retrieved_chunks": len(results),
                },
            )

            return RAGResult(
                answer="Não foi possível validar as referências "
                       "da resposta gerada."
            )

        cited_sources = [
            source
            for source in sources
            if source.reference in validation["valid_citations"]
        ]

        langfuse.update_current_span(
            metadata={
                "outcome": "success",
                "retrieved_chunks": len(sources),
                "cited_chunks": len(cited_sources),
                "has_citations": validation["has_citations"],
            },
        )

        return RAGResult(
            answer=answer,
            sources=cited_sources
        )