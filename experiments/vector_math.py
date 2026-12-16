import math

def dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))

def magnitude(vector: list[float]) -> float:
    return math.sqrt(sum(value ** 2 for value in vector))

def cosine_similarity(a: list[float], b: list[float]) -> float:
    denominator = magnitude(a) * magnitude(b)

    if denominator == 0:
        raise ValueError("Cannot compute cosine similarity for zero-length vectors.")

    similarity = dot_product(a, b) / denominator

    return max(-1.0, min(1.0, similarity))

def euclidean_distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x-y) ** 2 for x, y in zip(a, b, strict=True)))


if __name__ == "__main__":
    a = [3.0, 2.0]
    b = [2.0, 3.0]

    print("Vector A:", a)
    print("Vector B:", b)
    print("Dot product:", dot_product(a, b))
    print("Magnitude A:", magnitude(a))
    print("Magnitude B:", magnitude(b))
    print("Cosine similarity:", cosine_similarity(a, b))
    print("Euclidean distance:", euclidean_distance(a, b))