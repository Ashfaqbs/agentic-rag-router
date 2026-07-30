import weaviate
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.ingest import COLLECTION_NAME, EMBEDDING_MODEL_NAME

_embedder: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


class RetrievedChunk(BaseModel):
    text: str
    source_file: str
    score: float


class DocumentSummary(BaseModel):
    source_file: str
    chunk_count: int


class ChunkPreview(BaseModel):
    chunk_index: int
    text: str
    vector_dims: int
    vector_preview: list[float]


def _connect() -> weaviate.WeaviateClient:
    return weaviate.connect_to_custom(
        http_host=settings.weaviate_host,
        http_port=settings.weaviate_port,
        http_secure=False,
        grpc_host=settings.weaviate_host,
        grpc_port=50051,
        grpc_secure=False,
    )


def search(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    embedder = _get_embedder()
    query_vector = embedder.encode([query])[0]

    client = _connect()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        response = collection.query.near_vector(
            near_vector=list(query_vector),
            limit=top_k,
            return_metadata=weaviate.classes.query.MetadataQuery(distance=True),
        )
        return [
            RetrievedChunk(
                text=obj.properties["text"],
                source_file=obj.properties["source_file"],
                score=obj.metadata.distance,
            )
            for obj in response.objects
        ]
    finally:
        client.close()


def list_ingested_documents() -> list[DocumentSummary]:
    client = _connect()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        objects = collection.query.fetch_objects(limit=10000).objects
        counts: dict[str, int] = {}
        for obj in objects:
            source_file = obj.properties["source_file"]
            counts[source_file] = counts.get(source_file, 0) + 1
        return [
            DocumentSummary(source_file=source_file, chunk_count=count)
            for source_file, count in sorted(counts.items())
        ]
    finally:
        client.close()


def fetch_document_chunks(source_file: str, preview_dims: int = 8) -> list[ChunkPreview]:
    client = _connect()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        response = collection.query.fetch_objects(
            filters=weaviate.classes.query.Filter.by_property("source_file").equal(
                source_file
            ),
            limit=1000,
            include_vector=True,
        )
        previews = []
        for obj in response.objects:
            vector = obj.vector.get("default", []) if isinstance(obj.vector, dict) else (obj.vector or [])
            previews.append(
                ChunkPreview(
                    chunk_index=obj.properties["chunk_index"],
                    text=obj.properties["text"],
                    vector_dims=len(vector),
                    vector_preview=list(vector[:preview_dims]),
                )
            )
        return sorted(previews, key=lambda p: p.chunk_index)
    finally:
        client.close()
