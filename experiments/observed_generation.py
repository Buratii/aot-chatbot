import asyncio

from dotenv import load_dotenv
from langfuse import observe, get_client
from langfuse.openai import AsyncOpenAI

from app.core.config import settings


load_dotenv()

langfuse = get_client()

@observe(name="observed-generation")
async def answer_question(question: str) -> str:

    async with AsyncOpenAI(
        api_key=settings.openai_api_key,
    ) as client:

        response = await client.responses.create(
            model= settings.openai_model,
            input=question,
            max_output_tokens=1000
        )

        print("Usage:", response.usage)
        print("Trace URL:", langfuse.get_trace_url())

        if response.status != "completed":
            raise RuntimeError(
                "LLM response not completed."
            )

        return response.output_text

async def main() -> None:
    answer = await answer_question(
        "Qual era a principal motivação de Erwin Smith?"
    )

    print("Response:", answer)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        langfuse.flush()