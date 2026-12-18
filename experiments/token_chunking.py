import tiktoken

from document_loader import load_documents
from chunking import create_structured_chunks

encoding = tiktoken.encoding_for_model(
    "text-embedding-3-small"
)

def count_tokens(text: str) -> int:
    return len(encoding.encode(text))

def token_based_chunking(text: str, chunk_size: int = 40) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Invalid chunk size.")

    tokens = encoding.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))

        while end > start:
            try:
                chunk = encoding.decode(tokens[start:end], errors="strict")

                if count_tokens(chunk) <= chunk_size:
                    break

            except UnicodeDecodeError:
                pass

            end -= 1

        else:
            raise ValueError("Unable to split tokens safely.")

        chunks.append(chunk)
        start = end

    return chunks

if __name__ == "__main__":
    documents = load_documents()
    document = documents[0]
    content = document["content"]

    chunks = token_based_chunking(
        content,
        chunk_size=40
    )
    

    print("Document:", document["metadata"]["title"])
    print("Original characters:", len(content))
    print("Original tokens:", count_tokens(content))
    print("Total chunks:", len(chunks))
    print("Content preserved:", "".join(chunks) == content)

    for index, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {index} ---")
        print("Characters:", len(chunk))
        print("Tokens:", count_tokens(chunk))
        print(chunk)

    structured_chunks = create_structured_chunks(document)

    print("\n====== Structured Chunks ======")

    for chunk in structured_chunks:
        content = chunk["content"]
        embedding_text = chunk["embedding_text"]

        print(f"\nID: {chunk['id']}")
        print("Section:", chunk["metadata"]["section"])
        print("Characters:", len(content))
        print("Content tokens:", count_tokens(content))
        print("Embedding tokens:", count_tokens(embedding_text))