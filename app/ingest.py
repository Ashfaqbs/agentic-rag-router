import logging
from pathlib import Path

import weaviate
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

COLLECTION_NAME = "Document"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def ensure_collection(client: weaviate.WeaviateClient) -> None:
    if client.collections.exists(COLLECTION_NAME):
        return
    client.collections.create(
        name=COLLECTION_NAME,
        vectorizer_config=weaviate.classes.config.Configure.Vectorizer.none(),
        properties=[
            weaviate.classes.config.Property(
                name="text", data_type=weaviate.classes.config.DataType.TEXT
            ),
            weaviate.classes.config.Property(
                name="source_file", data_type=weaviate.classes.config.DataType.TEXT
            ),
            weaviate.classes.config.Property(
                name="chunk_index", data_type=weaviate.classes.config.DataType.INT
            ),
        ],
    )


def ingest_all(pdf_dir: str) -> int:
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    client = weaviate.connect_to_custom(
        http_host=settings.weaviate_host,
        http_port=settings.weaviate_port,
        http_secure=False,
        grpc_host=settings.weaviate_host,
        grpc_port=50051,
        grpc_secure=False,
    )
    total_chunks = 0

    try:
        ensure_collection(client)
        collection = client.collections.get(COLLECTION_NAME)

        pdf_paths = list(Path(pdf_dir).glob("*.pdf")) + list(Path(pdf_dir).glob("*.PDF"))
        logger.info("Found %d PDF files in %s", len(pdf_paths), pdf_dir)

        for pdf_path in pdf_paths:
            text = extract_pdf_text(pdf_path)
            chunks = chunk_text(text)
            if not chunks:
                logger.warning("No extractable text in %s, skipping", pdf_path.name)
                continue

            embeddings = embedder.encode(chunks)
            with collection.batch.dynamic() as batch:
                for idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
                    batch.add_object(
                        properties={
                            "text": chunk,
                            "source_file": pdf_path.name,
                            "chunk_index": idx,
                        },
                        vector=vector.tolist(),
                    )
            total_chunks += len(chunks)
            logger.info("Ingested %d chunks from %s", len(chunks), pdf_path.name)

        return total_chunks
    finally:
        client.close()


if __name__ == "__main__":
    count = ingest_all(settings.pdf_source_dir)
    logger.info("Done. Ingested %d total chunks.", count)
