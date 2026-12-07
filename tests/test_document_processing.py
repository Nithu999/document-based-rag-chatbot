from app.services.document_service import (
    chunk_pages,
    clean_text,
    join_pages,
    split_pages,
)
from app.services.vector_store import _keyword_tsquery


def test_clean_text_removes_nul_and_collapses_whitespace():
    assert clean_text("Hello\x00   world\n\n\n\nNext  line ") == "Hello world\n\nNext line"


def test_pages_round_trip():
    pages = ["page one", "", "page three"]
    assert split_pages(join_pages(pages)) == pages


def test_chunk_pages_assigns_start_page_numbers():
    pages = ["alpha " * 100, "beta " * 100, "gamma " * 100]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)

    assert chunks, "expected chunks"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        first_word = chunk.content.split()[0]
        expected_page = {"alpha": 1, "beta": 2, "gamma": 3}[first_word]
        assert chunk.page_number == expected_page
        assert len(chunk.content) <= 200


def test_chunk_pages_empty_document():
    assert chunk_pages(["", "  "]) == []


def test_keyword_tsquery_is_sanitised():
    assert _keyword_tsquery("What's the revenue & (profit)?") == "profit | revenue | the | what"
    assert _keyword_tsquery("!!! ???") is None
