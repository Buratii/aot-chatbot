import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

text = "Levi é um soldado extremamente habilidoso em combate."

response = client.embeddings.create(
    model=os.environ["OPENAI_EMBEDDING_MODEL"],
    input=text,
)

embedding = response.data[0].embedding

print("Text:", text)
print("Model:", response.model)
print("Type:", type(embedding))
print("Dimensions:", len(embedding))
print("First 10 values:", embedding[:10])
print("Usage:", response.usage)