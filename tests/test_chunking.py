from src.rag.ingest import chunk_text, clean_text, looks_like_references, mostly_numbers




def test_chunks_are_not_longer_than_chunk_size():
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert all(len(c) <= 500 for c in chunks)


def test_overlap_works():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = chunk_text(text, chunk_size=300, overlap=100)
    assert chunks[0][-100:] == chunks[1][:100]

def test_clean_text_fixes_ligatures_and_hyphens():
    assert clean_text("ef\ufb01cient trans- former") == "efficient transformer"


def test_chunks_do_not_cut_words():
    text = " ".join("w%03d" % i for i in range(300))
    known_words = set(text.split())
    for c in chunk_text(text, chunk_size=200, overlap=40):
        assert all(w in known_words for w in c.split())


def test_reference_chunk_is_detected():
    ref = ("A. Smith. 2015. Title. In Proceedings of X, pages 1-9. B. Lee. 2016. "
           "Title. arXiv preprint. C. Wu. 2017. D. Ko. 2018. E. Ng. 2019.")
    assert looks_like_references(ref)
    assert not looks_like_references("SBERT is faster than InferSent on GPU.")


def test_number_table_is_detected():
    table = "Claude 59.9% 55.9% 56.8% 57.2% 60.1% GPT 75.8% 57.2% 53.8% 55.4% 63.2%"
    assert mostly_numbers(table)
    assert not mostly_numbers("SBERT is faster than InferSent on GPU.")