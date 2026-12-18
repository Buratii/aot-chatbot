import os

from dotenv import load_dotenv
from openai import OpenAI

from document_loader import load_documents
from chunking import (
    fixed_size_chunking,
    sliding_window_chunking,
    create_structured_chunks
)
from token_chunking import (
    token_based_chunking,
    count_tokens
)

from vector_math import cosine_similarity

load_dotenv()

client = OpenAI()
model = os.environ["OPENAI_EMBEDDING_MODEL"]

def prepare_strategies(document: dict) -> dict[str, list[str]]:
    content = document["content"]

    structured_chunks = create_structured_chunks(document)

    return {
        "Fixed Size": fixed_size_chunking(
            content,
            chunk_size=200
        ),
        "Sliding Window": sliding_window_chunking(
            content,
            chunk_size=200,
            overlap=50
        ),
        "Token based": token_based_chunking(
            content,
            chunk_size=40
        ),
        "Structure Based": [
            chunk["content"]
            for chunk in structured_chunks
        ],
        "Structure Based + Enrichment": [
            chunk["embedding_text"]
            for chunk in structured_chunks
        ]
    }

def create_embeddings(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        model=model,
        input=texts
    )

    return [
        item.embedding for item in sorted(
            response.data,
            key=lambda item: item.index
        )
    ]

def index_strategies(strategies: dict) -> dict:
    indexes = {}

    for name, chunks in strategies.items():
        embeddings = create_embeddings(chunks)

        indexes[name] = {
            "chunks": chunks,
            "embeddings": embeddings
        }

        print(f"\nIndexed: {name}")
        print("Chunks:", len(chunks))
        print("Tokens:", sum(count_tokens(c) for c in chunks))

    return indexes

def search(
    query_embeddings: list[float],
    chunks: list[str],
    embeddings: list[list[float]],
    top_k: int = 2
) -> list[dict]:
    results = []

    for chunk, embedding in zip(
        chunks,
        embeddings,
        strict=True
    ):
        results.append({
                "content": chunk,
                "score": cosine_similarity(
                    query_embeddings,
                    embedding
                )
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]

if __name__ == "__main__":
    documents = load_documents()
    document = documents[0]

    strategies = prepare_strategies(document)
    indexes = index_strategies(strategies)

    queries = [
        "Qual era a principal motivação de Erwin?",
        "O que aconteceu com o pai de Erwin?",
        "Qual era a relação entre Erwin e Armin?",
        "Por que Erwin sentia culpa?"
    ]

    query_embeddings = create_embeddings(queries)

    for query, query_embedding in zip(
        queries,
        query_embeddings,
        strict=True
    ):
        print(f"\n========== {query} ==========")

        for name, index in indexes.items():
            results = search(
                query_embedding,
                index["chunks"],
                index["embeddings"],
                top_k=2
            )

            print(f"\n--- {name} ---")

            for position, result in enumerate(results, start=1):
                print(f"\nPosition: {position}")
                print(f"Score: {result['score']:.4f}")
                print(result["content"])
