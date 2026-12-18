from pathlib import Path

import frontmatter

DATA_PATH = Path("data/knowledge")

def load_documents():
    documents = []

    for file_path in sorted(DATA_PATH.rglob("*.md")):
        post = frontmatter.load(file_path)

        documents.append({
                "metadata": post.metadata,
                "content": post.content,
                "path": str(file_path)
            })

    return documents

if __name__ == "__main__":
    documents = load_documents()

    print(f"Loaded documents: {len(documents)}")

    for document in documents:
        print("\n--- Document ---")
        print("Path:", document["path"])
        print("Metadata:", document["metadata"])
        print("Content:", document["content"])
  