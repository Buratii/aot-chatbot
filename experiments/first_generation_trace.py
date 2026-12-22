import asyncio

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.openai import AsyncOpenAI

from app.core.config import settings


load_dotenv()

langfuse = get_client()

async def main() -> None:
    query = "Qual era a principal motivação de Erwin Smith?"

    async with AsyncOpenAI(
        api_key=settings.openai_api_key,
    ) as client:

        with langfuse.start_as_current_observation(
            as_type="span",
            name="first-generation-trace",
            input=query,
        ) as root:

            with langfuse.start_as_current_observation(
                as_type="generation",
                name="openai-generation",
                model=settings.openai_model,
                input=query,
                model_parameters={
                    "max_output_tokens": 1000,
                },
            ) as generation:

                response = await client.responses.create(
                    model= settings.openai_model,
                    input= query,
                    max_output_tokens= 1000,
                )

                generation.update(
                    output= response.output_text,
                    metadata={
                        "status": response.status
                    }
                )

                if response.usage:
                    generation.update(
                        usage_details={
                            "input": response.usage.input_tokens,
                            "output": response.usage.output_tokens,
                            "total": response.usage.total_tokens,
                        },
                        metadata={
                            "status": response.status,
                            "provider_usage": response.usage.model_dump(),
                        }
                    )

            root.update(
                output=response.output_text
            )

            print("Response:", response.output_text)
            print("Usage:", response.usage)
            print("Trace URL:", langfuse.get_trace_url())

if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        langfuse.flush()