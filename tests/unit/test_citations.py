import pytest

from app.features.rag.citations import validate_citations


@pytest.mark.parametrize(
    "text, expected_citations, expected_invalid",
    [
        ("Erwin buscava a verdade. [1][2]", [1, 2], []),
        ("Erwin buscava a verdade. [7]", [7], [7]),
        ("Erwin buscava a verdade.", [], []),
        ("Erwin buscava a verdade. [1][1]", [1], []),
        ("Erwin buscava a verdade. [1][7]", [1, 7], [7]),
        ("Não encontrei informações suficientes.", [], []),
    ]
)
def test_validate_citations(
    text: str,
    expected_citations: list[int],
    expected_invalid: list[int]
) -> None:

    result = validate_citations(
        text=text,
        available_references={1, 2, 3}
    )

    assert result["citations"] == expected_citations

    assert result["invalid_citations"] == expected_invalid

    assert result["has_citations"] == bool(
        expected_citations
    )

    assert result["all_citations_valid"] == (
        not expected_invalid
    )