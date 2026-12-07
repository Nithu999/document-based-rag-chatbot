"""LangGraph RAG pipeline.

    START ─► contextualize ─► retrieve ─┬─► generate ───► END
                                        └─► no_context ─► END

* contextualize: rewrites a follow-up question into a standalone search query using the
  chat history (skipped when there is no history).
* retrieve:      hybrid pgvector + full-text search over the user's documents.
* generate:      answers from the retrieved excerpts only, citing them as [1], [2], ...
* no_context:    returns a grounded "not found" answer without calling the LLM.
"""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.core.database import SessionLocal
from app.core.exceptions import AppError, LLMProviderError
from app.services import vector_store
from app.services.embedding_service import embed_query
from app.services.llm_service import get_chat_model
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

Retriever = Callable[[str, list[int] | None, int], list[RetrievedChunk]]

NO_CONTEXT_ANSWER = (
    "I couldn't find information about that in the uploaded documents. "
    "Try rephrasing your question, or upload a document that covers this topic."
)

CONTEXTUALIZE_PROMPT = """\
Given the conversation history and a follow-up question, rewrite the follow-up into a \
standalone question that can be understood without the history. Resolve pronouns and \
references (e.g. "it", "that section", "the second one") using the history.
Do NOT answer the question. If it is already standalone, return it unchanged.
Return only the rewritten question, nothing else."""

ANSWER_PROMPT = """\
You are a precise assistant that answers questions about the user's documents.

Answer using ONLY the numbered document excerpts below.
- Cite every fact with the number of the excerpt it comes from, e.g. [1] or [2][3].
- If the excerpts do not contain the answer, say clearly that the uploaded documents \
do not contain that information. Do not use outside knowledge and never invent facts, \
numbers, quotes or citations.
- If the excerpts only partially answer the question, answer what you can and say what \
is missing.
- Be concise and well structured; use bullet points or short paragraphs where helpful.
- Answer in the same language as the question.

Document excerpts:
{context}"""


class RAGState(TypedDict, total=False):
    question: str
    chat_history: list[BaseMessage]
    document_ids: list[int] | None
    top_k: int
    search_query: str
    context: list[RetrievedChunk]
    answer: str


@dataclass
class RAGResult:
    answer: str
    search_query: str
    sources: list[RetrievedChunk] = field(default_factory=list)


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        location = f"{chunk.filename}, page {chunk.page_number}" if chunk.page_number else chunk.filename
        blocks.append(f"[{index}] ({location})\n{chunk.content}")
    return "\n\n---\n\n".join(blocks)


def format_history(messages: list[BaseMessage]) -> str:
    lines = []
    for message in messages:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {message.text}")
    return "\n".join(lines)


def _invoke_llm(llm: BaseChatModel, messages: list[BaseMessage]) -> str:
    try:
        response = llm.invoke(messages)
    except AppError:
        raise
    except Exception as error:
        logger.exception("LLM request failed")
        raise LLMProviderError() from error
    return response.text.strip()


def default_retriever(query: str, document_ids: list[int] | None, top_k: int) -> list[RetrievedChunk]:
    query_embedding = embed_query(query)
    with SessionLocal() as db:
        return vector_store.search(db, query, query_embedding, top_k=top_k, document_ids=document_ids)


def build_rag_graph(llm: BaseChatModel, retriever: Retriever):
    def contextualize(state: RAGState) -> dict[str, Any]:
        history = state.get("chat_history") or []
        question = state["question"]
        if not history:
            return {"search_query": question}
        rewritten = _invoke_llm(
            llm,
            [
                SystemMessage(CONTEXTUALIZE_PROMPT),
                HumanMessage(
                    f"Conversation history:\n{format_history(history)}\n\n"
                    f"Follow-up question: {question}"
                ),
            ],
        )
        return {"search_query": rewritten or question}

    def retrieve(state: RAGState) -> dict[str, Any]:
        query = state.get("search_query") or state["question"]
        top_k = state.get("top_k") or settings.retrieval_top_k
        return {"context": retriever(query, state.get("document_ids"), top_k)}

    def route_after_retrieval(state: RAGState) -> Literal["generate", "no_context"]:
        return "generate" if state.get("context") else "no_context"

    def generate(state: RAGState) -> dict[str, Any]:
        messages: list[BaseMessage] = [
            SystemMessage(ANSWER_PROMPT.format(context=format_context(state["context"]))),
            *(state.get("chat_history") or []),
            HumanMessage(state["question"]),
        ]
        return {"answer": _invoke_llm(llm, messages)}

    def no_context(_: RAGState) -> dict[str, Any]:
        return {"answer": NO_CONTEXT_ANSWER}

    graph = StateGraph(RAGState)
    graph.add_node("contextualize", contextualize)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("no_context", no_context)
    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieval)
    graph.add_edge("generate", END)
    graph.add_edge("no_context", END)
    return graph.compile()


class RAGPipeline:
    def __init__(self, llm: BaseChatModel, retriever: Retriever = default_retriever):
        self.graph = build_rag_graph(llm, retriever)

    @staticmethod
    def _inputs(
        question: str,
        chat_history: list[BaseMessage] | None,
        document_ids: list[int] | None,
        top_k: int | None,
    ) -> RAGState:
        return {
            "question": question,
            "chat_history": chat_history or [],
            "document_ids": document_ids or None,
            "top_k": top_k or settings.retrieval_top_k,
        }

    def invoke(
        self,
        question: str,
        chat_history: list[BaseMessage] | None = None,
        document_ids: list[int] | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        state = self.graph.invoke(self._inputs(question, chat_history, document_ids, top_k))
        return RAGResult(
            answer=state["answer"],
            search_query=state.get("search_query", question),
            sources=state.get("context") or [],
        )

    def stream(
        self,
        question: str,
        chat_history: list[BaseMessage] | None = None,
        document_ids: list[int] | None = None,
        top_k: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield events: `sources`, `token` (answer text deltas), then a final `result`."""
        state: dict[str, Any] = {}
        streamed_answer = False
        for mode, payload in self.graph.stream(
            self._inputs(question, chat_history, document_ids, top_k),
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") == "generate" and not isinstance(chunk, HumanMessage):
                    delta = chunk.text
                    if delta:
                        streamed_answer = True
                        yield {"type": "token", "content": delta}
            elif mode == "updates":
                for node, update in payload.items():
                    if not update:
                        continue
                    state.update(update)
                    if node == "retrieve":
                        yield {"type": "sources", "sources": update.get("context") or []}
                    elif node == "no_context" or (node == "generate" and not streamed_answer):
                        yield {"type": "token", "content": update["answer"]}

        yield {
            "type": "result",
            "result": RAGResult(
                answer=state.get("answer", ""),
                search_query=state.get("search_query", question),
                sources=state.get("context") or [],
            ),
        }


@lru_cache
def get_rag_pipeline() -> RAGPipeline:
    return RAGPipeline(get_chat_model())


def history_to_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
    """Convert (role, content) pairs to LangChain messages."""
    return [
        HumanMessage(content) if role == "user" else AIMessage(content)
        for role, content in history
    ]
