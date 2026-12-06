from src.rag.pipeline import build_prompt, extract_citations


def test_extract_citations_handles_formats_and_ignores_invalid():
    reply = "A [1]. B [2][3]. C [1, 3]. D [9]."
    assert extract_citations(reply, 5) == [1, 2, 3]


def test_no_citations():
    assert extract_citations("I could not find this in the documents.", 5) == []


def test_build_prompt_contains_source_page_and_question():
    passages = [{"source": "lim.pdf", "page": 3, "text": "some text"}]
    prompt = build_prompt("What is X?", passages)
    assert "[1] (lim.pdf, page 3)" in prompt
    assert "What is X?" in prompt