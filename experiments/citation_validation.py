import re

def extract_citations(text: str) -> set[int]:
    matches = re.findall(r"\[(\d+)\]", text)

    return {int(match) for match in matches}

def validate_citations(
    text: str,
    available_references: set[int],
) -> dict:
    citations = extract_citations(text)

    valid_citations = citations & available_references
    invalid_citations = citations - available_references

    return {
        "citations": sorted(citations),
        "valid_citations": sorted(valid_citations),
        "invalid_citations": sorted(invalid_citations),
        "has_citations": bool(citations),
        "all_citations_valid": not invalid_citations,
    }

if __name__ == "__main__":
    available_references = {1, 2, 3}

    examples = [
        "Erwin buscava descobrir a verdade. [1][2]",
        "Erwin buscava descobrir a verdade. [1][7]",
        "Erwin buscava descobrir a verdade.",
        "Erwin buscava a verdade. [1][1][2]",
        "Erwin herdou o Titã Colossal. [1]",
        "Não encontrei informações suficientes.",
    ]

    for example in examples:
        print("\nResponse:", example)

        result = validate_citations(
            text=example,
            available_references=available_references
        )
        for key, value in result.items():
            print(f"{key}: {value}")