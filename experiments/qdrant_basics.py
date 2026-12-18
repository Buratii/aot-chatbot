from qdrant_client import QdrantClient, models

client = QdrantClient(
    url="http://localhost:6333"
)

COLLECTION_NAME = "vector_math_experiment"

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=2,
            distance=models.Distance.COSINE
        )
    )

print(client.get_collections())

points = [
    models.PointStruct(
        id=1,
        vector=[3.0, 2.0],
        payload={"name": "Vector A"}
    ),
    models.PointStruct(
        id=2,
        vector=[2.0, 3.0],
        payload={"name": "Vector B"}
    ),
    models.PointStruct(
        id=3,
        vector=[-3.0, -2.0],
        payload={"name": "Vector C"}
    )
]

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

print("Points indexed:", client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count)

query_vector = [3.0, 2.0]

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=3,
    with_payload=True
).points

for result in results:
    print(f"\nID: {result.id}")
    print(f"Score: {result.score:.4f}")
    print("Payload:", result.payload)