import os

from dotenv import load_dotenv
from openai import OpenAI

from vector_math import cosine_similarity, magnitude

load_dotenv()

client = OpenAI()

texts = [
    "Erwin dedicou sua vida a descobrir a verdade sobre o mundo.",
    "O comandante queria provar que a teoria de seu pai estava correta.",
    "Levi é um soldado extremamente habilidoso em combate.",
    "Python é uma linguagem de programação."
]

response = client.embeddings.create(
    model=os.environ["OPENAI_EMBEDDING_MODEL"],
    input=texts
)

embeddings = [
    item.embedding for item in response.data
]

reference = embeddings[0]

print("Reference:", texts[0])
print("Magnitude:", magnitude(reference))
print()

for text, embedding in zip(texts, embeddings, strict=True):
    similarity = cosine_similarity(reference, embedding)

    print(f"Similarity: {similarity:.4f}")
    print(f"Text: {text}")
    print()

print("Usage:", response.usage)