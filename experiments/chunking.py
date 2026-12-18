from document_loader import load_documents

def fixed_size_chunking(
    text: str,
    chunk_size: int = 200,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    chunks = []

    for start in range(0, len(text), chunk_size):
        end = start + chunk_size

        chunks.append(text[start:end])

    return chunks

def sliding_window_chunking(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Invalid chunk size.")

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap.")

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(text), step):
        end = start + chunk_size

        chunks.append(text[start:end])

        if end >= len(text):
            break

    return chunks

def structure_based_chunking(
    text: str,
    title: str,
) -> list[dict[str, str]]:
    chunks = []
    current_section = "Introdução"
    current_lines = []

    text = text.removeprefix(f"# {title}\n")

    for line in text.splitlines():
        if line.startswith("## "):
            content = "\n".join(current_lines).strip()

            if content:
                chunks.append({
                        "section": current_section,
                        "content": content,
                    })

            current_section = line[3:].strip()
            current_lines = []

        else:
            current_lines.append(line)

    content = "\n".join(current_lines).strip()

    if content:
        chunks.append({
                "section": current_section,
                "content": content
            })

    return chunks

def create_structured_chunks(document: dict) -> list[dict]:
    metadata = document["metadata"]

    sections = structure_based_chunking(text=document["content"], title=metadata["title"])

    chunks = []

    for index, section in enumerate(sections):
        chunks.append({
                "id": f"{metadata['id']}-{index + 1}",
                "content": section["content"],
                "embedding_text": (
                    f"{metadata['title']} - "
                    f"{section['section']}\n\n"
                    f"{section['content']}"
                ),
                "metadata": {
                    **metadata,
                    "section": section["section"],
                    "chunk_index": index + 1,
                    "document_id": metadata["id"],
                    "path": document["path"]
                }
            })

    return chunks

if __name__ == "__main__":
    documents = load_documents()

    document = documents[0]

    chunks = create_structured_chunks(document)

    print("Document:", document["metadata"]["title"])
    print("Total chunks:", len(chunks))

    for chunk in chunks:
        print("\n--- Chunk ---")
        print("ID:", chunk["id"])
        print("Metadata:", chunk["metadata"])
        print("Content length:", len(chunk["content"]))
        print("Embedding text:", chunk["embedding_text"])

# if __name__ == "__main__":
#     documents = load_documents()
#     document = documents[0]
#     content = document["content"]

#     strategies ={
#       "Fixed size": fixed_size_chunking(content, chunk_size=200),
#       "Sliding window": slinding_window_chunking(content, chunk_size=200, overlap=50)
#     }

#     print("Document:", document["metadata"]["title"])
#     print("Original length:", len(content))

#     for name, chunks in strategies.items():
#       print(f"\n====== {name} ======")
#       print("Total chunks:", len(chunks))

#       total_characters = sum(len(chunk) for chunk in chunks)

#       print("Total characters:", total_characters)
#       print("Duplicated characters:", total_characters - len(content))

#       for index, chunk in enumerate(chunks, start=1):
#         print(f"\n--- Chunk {index} ---")
#         print(f"Length: {len(chunk)}")
#         print(chunk)