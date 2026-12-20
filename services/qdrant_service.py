import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv(".env")

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "accounting_standards"
)


def get_qdrant_client():
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=60
    )


def get_collection_info():
    client = get_qdrant_client()
    return client.get_collection(COLLECTION_NAME)


def retrieve_chunks(
    query_vector: list[float],
    top_k: int = 100
) -> list[dict]:

    if len(query_vector) != 4096:
        raise ValueError("Dimension incorrecte.")

    client = get_qdrant_client()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
        search_params=models.SearchParams(exact=True)
    )

    return [
        {
            "point_id": str(point.id),
            "score": float(point.score),
            "payload": point.payload or {}
        }
        for point in results.points
    ]