from first_rag import validate_response


if __name__ == "__main__":
    examples = [
        "Erwin buscava a verdade. [1][2]",
        "Erwin buscava a verdade. [7]",
        "Não encontrei informações suficientes.",
    ]

    for example in examples:
        print("\nOriginal response:", example)

        answer = validate_response(
            answer=example,
            available_references={1, 2, 3},
        )

        print("Final response:", answer)