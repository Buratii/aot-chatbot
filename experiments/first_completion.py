import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.responses.create(
    model=os.environ["OPENAI_MODEL"],
    input="Quem é Eren Yeager em Attack on Titan?",
    max_output_tokens=1000
)

print(response.output_text)
print("\n--- Token Usage ---")
print(response.usage)