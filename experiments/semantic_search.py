import os

from dotenv import load_dotenv
from openai import OpenAI

from vector_math import cosine_similarity

load_dotenv()

client = OpenAI()
model = os.environ["OPENAI_EMBEDDING_MODEL"]

documents = [
    "Erwin Smith dedicou sua vida a descobrir a verdade sobre o mundo.",
    "Levi Ackerman possui habilidades excepcionais de combate.",
    "Mikasa Ackerman possui uma forte ligação emocional com Eren.",
    "Armin Arlert sonhava em conhecer o oceano e explorar o mundo exterior.",
    "Eren Yeager buscava liberdade acima de tudo.",
    "Hange Zoe dedicava seu tempo a estudar os Titãs.",
    "Reiner Braun enfrentava conflitos internos entre suas identidades.",
    "Zeke Yeager acreditava que a eutanásia dos eldianos acabaria com seu sofrimento."
]

def create_embeddings(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        model=model,
        input=texts
    )

    return [item.embedding for item in response.data]

document_embeddings = create_embeddings(documents)

print(f"Indexed documents: {len(documents)}")

def semantic_search(query: str, top_k: int = 3, score_threshold: float = 0.4):
    query_embedding = create_embeddings([query])[0]

    results = []

    for document, embedding in zip(documents, document_embeddings, strict=True):
        score = cosine_similarity(query_embedding, embedding)

        if score >= score_threshold:
            results.append({
                    "document": document,
                    "score": score
                })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]

while True:
    query = input("\nSearch: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    results = semantic_search(query, top_k=3, score_threshold=0.4)

    if not results:
        print("No relevant documents found.")
        continue

    print("\n--- Search Results ---")

    for index, result in enumerate(results, start=1):
        print(f"\n{index}. Score: {result['score']:.4f}")
        print(result["document"])