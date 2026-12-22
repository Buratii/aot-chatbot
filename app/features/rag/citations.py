import re

from langfuse import observe

def extract_citations(text: str) -> set[int]:
    matches = re.findall(r"\[(\d+)\]", text)

    return {int(match) for match in matches}

@observe(
    name="citation-validation",
    capture_input=False,
    capture_output=True,
)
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