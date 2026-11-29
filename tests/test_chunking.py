from src.rag.ingest import chunk_text


def test_chunks_are_not_longer_than_chunk_size():
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert all(len(c) <= 500 for c in chunks)


def test_overlap_works():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = chunk_text(text, chunk_size=300, overlap=100)
    assert chunks[0][-100:] == chunks[1][:100]