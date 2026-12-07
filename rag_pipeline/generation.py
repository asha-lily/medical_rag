import logging
import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama

from rag_pipeline.config import GenerationConfig
from rag_pipeline.retrieval import DocumentRetriever

log = logging.getLogger(__name__)


def _build_prompt(config: GenerationConfig) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", config.system_prompt),
            ("human", config.human_template),
        ]
    )


def _format_context(docs: list[Document]) -> str:
    """Format retrieved documents into a context string with source citations."""
    if not docs:
        return "No relevant context found."
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{i}] Source: {source}, page {page}\n{doc.page_content}")
    return "\n\n".join(parts)


_CITATION = re.compile(r"\[(\d+)\]")


def cited_indices(answer: str) -> list[int]:
    """Extract numbers cited in the answer, in the order they first appear."""
    return list(dict.fromkeys(int(n) for n in _CITATION.findall(answer)))


def format_sources(answer: str, docs: list[Document]) -> str:
    """Build the Sources list from the metadata of the extracts the answer cites.

    The model only writes [i] markers, so file names and pages can't be
    miscopied. Citations to extracts that don't exist are skipped here.
    Returns "" if nothing valid is cited.
    """
    lines = []
    for i in cited_indices(answer):
        if not 1 <= i <= len(docs):
            log.warning(
                "Answer cites [%d], but only %d extracts were given", i, len(docs)
            )
            continue
        md = docs[i - 1].metadata
        lines.append(
            f"[{i}] {md.get('medicine_name', 'Unknown')} leaflet, "
            f"page {md.get('page', '?')}, "
            f'section "{md.get("heading", "unknown")}"'
        )
    return "Sources:\n" + "\n".join(lines) if lines else ""


def strip_citations(answer: str) -> str:
    """Remove [n] markers, e.g. before RAGAS faithfulness, which can't verify them."""
    return re.sub(r"[ \t]*\[\d+\]", "", answer).strip()


def create_answer_chain(config: GenerationConfig | None = None):
    """Return an LCEL chain: already-retrieved docs → prompt → LLM → string.

    Invoke it with {"question": str, "docs": list[Document]}. Use this when
    retrieval happens separately, e.g. in evaluation.
    """
    if config is None:
        config = GenerationConfig()

    llm = ChatOllama(
        model=config.model_name,
        num_predict=config.max_tokens,
        temperature=config.temperature,
    )

    return (
        RunnablePassthrough.assign(context=lambda x: _format_context(x["docs"]))
        | _build_prompt(config)
        | llm
        | StrOutputParser()
    )


def create_rag_chain(
    retriever: DocumentRetriever, config: GenerationConfig | None = None
):
    """Return an LCEL chain: retriever → prompt → LLM → string → sources list.

    Invoke it with a question string; it returns {docs, question, answer, sources}.
    """
    return (
        RunnableParallel(docs=retriever, question=RunnablePassthrough())
        .assign(answer=create_answer_chain(config))
        .assign(sources=lambda x: format_sources(x["answer"], x["docs"]))
    )


def generate(
    question: str,
    retriever: DocumentRetriever,
    config: GenerationConfig | None = None,
) -> dict:
    """Run a single RAG query.

    Returns a dict with:
        question (str)
        answer   (str)            — with inline [i] citations
        sources  (str)            — "Sources:" list for the cited extracts, or ""
        docs     (list[Document]) — the chunks the answer was generated from
    """
    chain = create_rag_chain(retriever, config)
    result = chain.invoke(question)

    log.info("Q: %s", question)
    log.info("A: %s", result["answer"])
    if result["sources"]:
        log.info("%s", result["sources"])
    log.info("Retrieved extracts:")
    for i, doc in enumerate(result["docs"], start=1):
        log.info(
            "  [%d] %s, page %s (%s)",
            i,
            doc.metadata.get("source", "unknown"),
            doc.metadata.get("page", "?"),
            doc.metadata.get("heading", "no heading"),
        )
    return result
