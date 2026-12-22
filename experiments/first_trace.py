import time

from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

langfuse = get_client()

if not langfuse.auth_check():
    raise RuntimeError("Langfuse authentication failed.")

with langfuse.start_as_current_observation(
    as_type="span",
    name="first-rag-trace",
    input="Qual era a motivação de Erwin?",
) as root:

    with langfuse.start_as_current_observation(
        as_type="span",
        name="retrieval-simulated",
    ) as retrieval:
        
        time.sleep(0.2)

        retrieval.update(
            output={
                "chunks": 1,
                "document": "Erwin Smith",
            },
        )

    with langfuse.start_as_current_observation(
        as_type="span",
        name="generation-simulated",
    ) as generation:
        
        time.sleep(0.5)

        generation.update(
            output="Erwin desejava descobrir a verdade."
        )

        print("Trace ID:", langfuse.get_current_trace_id())
        print("Trace URL:", langfuse.get_trace_url())

langfuse.flush()