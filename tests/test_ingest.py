from app.ingest import chunk_text


def test_chunk_text_splits_long_text_with_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)


def test_chunk_text_returns_single_chunk_for_short_text():
    text = "short document"
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert chunks == ["short document"]
