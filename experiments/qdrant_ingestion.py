import os

from uuid import uuid5, NAMESPACE_URL
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models

from document_loader import load_documents
from chunking import create_structured_chunks

load_dotenv()

openai_client = OpenAI()

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"]
)

COLLECTION_NAME = os.environ["QDRANT_COLLECTION"]
EMBEDDING_MODEL = os.environ["OPENAI_EMBEDDING_MODEL"]
EMBEDDING_DIMENSIONS = 1536

def ensure_collection() -> None:
    if qdrant_client.collection_exists(COLLECTION_NAME):
        return

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=EMBEDDING_DIMENSIONS,
            distance=models.Distance.COSINE
        )
    )

    print(f"Collection created: {COLLECTION_NAME}")

def prepare_chunks() -> list[dict]:
    documents = load_documents()
    chunks = []

    for document in documents:
        chunks.extend(create_structured_chunks(document))

    return chunks

def create_embeddings(texts: list[str]) -> list[list[float]]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    print("Embedding usage:", response.usage)

    return [
        item.embedding for item in sorted(
            response.data, 
            key=lambda item: item.index
        )
    ]

def generate_point_id(chunk_id: str) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            f"aot-chatbot:{chunk_id}"
        )
    )

def ingest() -> None:
    ensure_collection()

    chunks = prepare_chunks()

    if not chunks:
        print("No chunks found.")
        return

    print("Total chunks:", len(chunks))

    embeddings = create_embeddings([
            chunk["content"] for chunk in chunks
        ])

    points = []

    for chunk, embedding in zip(
        chunks, embeddings, strict=True
    ):
        points.append(
            models.PointStruct(
                id=generate_point_id(chunk["id"]),
                vector=embedding,
                payload={
                    **chunk["metadata"],
                    "chunk_id": chunk["id"],
                    "content": chunk["content"],
                    "embedding_text": chunk["embedding_text"],
                    "embedding_model": EMBEDDING_MODEL
                }
            )
        )

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    count = qdrant_client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print("Points upserted:", len(points))
    print("Total points:", count)


if __name__ == "__main__":
    ingest()