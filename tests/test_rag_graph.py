from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from app.services.rag_service import NO_CONTEXT_ANSWER, RAGPipeline
from app.services.vector_store import RetrievedChunk


def make_chunk(content: str, page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        document_id=10,
        filename="report.pdf",
        page_number=page,
        chunk_index=0,
        content=content,
        similarity=0.9,
        score=0.03,
    )


class RecordingRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def __call__(self, query, document_ids, top_k):
        self.calls.append((query, document_ids, top_k))
        return self.chunks


def test_answers_from_retrieved_context():
    llm = GenericFakeChatModel(messages=iter([AIMessage("Revenue was $5M [1].")]))
    retriever = RecordingRetriever([make_chunk("Revenue in 2025 was $5M.")])

    result = RAGPipeline(llm, retriever).invoke("What was revenue?", document_ids=[10], top_k=3)

    assert result.answer == "Revenue was $5M [1]."
    assert result.search_query == "What was revenue?"  # no history -> no rewrite
    assert retriever.calls == [("What was revenue?", [10], 3)]
    assert result.sources[0].filename == "report.pdf"


def test_follow_up_question_is_rewritten_before_retrieval():
    llm = GenericFakeChatModel(
        messages=iter([AIMessage("What was revenue in 2024?"), AIMessage("It was $4M [1].")])
    )
    retriever = RecordingRetriever([make_chunk("Revenue in 2024 was $4M.")])
    history = [HumanMessage("What was revenue in 2025?"), AIMessage("It was $5M [1].")]

    result = RAGPipeline(llm, retriever).invoke("And in 2024?", chat_history=history)

    assert result.search_query == "What was revenue in 2024?"
    assert retriever.calls[0][0] == "What was revenue in 2024?"
    assert result.answer == "It was $4M [1]."


def test_no_context_skips_llm():
    llm = GenericFakeChatModel(messages=iter([]))  # would raise if called
    result = RAGPipeline(llm, RecordingRetriever([])).invoke("Unknown topic?")

    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []


def test_stream_emits_sources_tokens_and_result():
    llm = GenericFakeChatModel(messages=iter([AIMessage("Revenue was $5M [1].")]))
    pipeline = RAGPipeline(llm, RecordingRetriever([make_chunk("Revenue was $5M.")]))

    events = list(pipeline.stream("What was revenue?"))
    types = [event["type"] for event in events]

    assert types[0] == "sources"
    assert types[-1] == "result"
    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    assert tokens == "Revenue was $5M [1]."
    assert events[-1]["result"].answer == "Revenue was $5M [1]."
