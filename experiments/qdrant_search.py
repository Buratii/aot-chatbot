import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

load_dotenv()

openai_client = OpenAI()

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"]
)

COLLECTION_NAME = os.environ["QDRANT_COLLECTION"]
EMBEDDING_MODEL = os.environ["OPENAI_EMBEDDING_MODEL"]

def create_query_embeddings(query: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    )

    print("Embedding usage:", response.usage)

    return response.data[0].embedding

def search(
    query: str,
    top_k: int = 3,
    score_threshold: float | None = None,
    query_filter: models.Filter | None = None
) -> list[models.ScoredPoint]:

    query_embedding = create_query_embeddings(query)

    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        score_threshold=score_threshold,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=False
    )

    return response.points

def print_results(results: list[models.ScoredPoint]) -> None:
    if not results:
        print("No relevant documents found.")
        return

    for position, result in enumerate(results, start=1):
        payload = result.payload or {}

        print(f"\n--- Result {position} ---")
        print(f"Score: {result.score:.4f}")
        print("Document:", payload.get("title"))
        print("Section:", payload.get("section"))
        print("Source:", payload.get("path"))
        print("Content:", payload.get("content"))

def create_section_filter(section: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="section",
                match=models.MatchValue(
                    value=section
                )
            )
        ]
    )

if __name__ == "__main__":
    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        section = input(
            "Section filter (optional): ",
        ).strip()

        threshold_input = input(
            "Score threshold (optional): "
        ).strip()

        query_filter = (
            create_section_filter(section)
            if section
            else None
        )

        score_threshold = (
            float(threshold_input)
            if threshold_input
            else None
        )

        results = search(
            query=query,
            top_k=3,
            score_threshold=score_threshold,
            query_filter=query_filter
        )

        print_results(results)