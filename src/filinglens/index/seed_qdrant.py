"""Copy the vectors from the embedded Qdrant index (baked into the image) to a Qdrant server.

Used once by docker-compose, where the API and the worker are separate processes and so cannot
share the embedded index (it takes an exclusive file lock).

    QDRANT_URL=http://localhost:6333 uv run python -m filinglens.index.seed_qdrant
"""
from qdrant_client import QdrantClient, models

from filinglens.config import INDEX, QDRANT_URL
from filinglens.index.store import COLLECTIONS, DIM


def main() -> None:
    if not QDRANT_URL:
        raise SystemExit("Set QDRANT_URL to the server to seed.")
    src, dst = QdrantClient(path=str(INDEX / "qdrant")), QdrantClient(url=QDRANT_URL)
    for name in COLLECTIONS.values():
        if dst.collection_exists(name):
            dst.delete_collection(name)
        dst.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
        offset, total = None, 0
        while True:
            points, offset = src.scroll(name, limit=256, offset=offset, with_vectors=True, with_payload=True)
            if points:
                dst.upsert(name, [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
                total += len(points)
            if offset is None:
                break
        print(f"{name}: {total} points")
    src.close()


if __name__ == "__main__":
    main()
