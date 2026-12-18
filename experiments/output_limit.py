import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

for limit in [50, 200, 1000]:
    response = client.responses.create(
        model=os.environ["OPENAI_MODEL"],
        input="Explique detalhadamente a motivação de Erwin Smith.",
        max_output_tokens=limit,
    )

    print(f"\n--- Limit: {limit} ---")
    print("Status:", response.status)
    print("Incomplete details:", response.incomplete_details)
    print("Response:", response.output_text)
    print("Usage:", response.usage)