"""
uv run uvicorn rag_pipeline.api.main:app --reload --env-file .env

Then, go to the built-in FastAPI UI to try out sending requests: http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

import ollama
from fastapi import FastAPI, HTTPException, Request
from langchain_core.documents import Document
from langfuse.langchain import CallbackHandler

from rag_pipeline.api.schemas import QueryRequest, QueryResponse, Source
from rag_pipeline.config import GenerationConfig
from rag_pipeline.generation import cited_indices, create_rag_chain
from rag_pipeline.retrieval import create_retriever
from rag_pipeline.vector_store import (
    create_embedding_model,
    load_vector_store,
    vector_store_exists,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the models and build the RAG chain once, before serving requests.

    A Langfuse CallbackHandler is added so that a trace of every chain run is sent to Langfuse.
    """
    if not vector_store_exists():
        raise RuntimeError(
            "Vector store not found. Run `uv run python -m rag_pipeline.run_indexing` first."
        )
    log.info("Loading embedding model and vector store...")
    embedding_model = create_embedding_model()
    store = load_vector_store(embedding_model)
    retriever = create_retriever(store, embedding_model)
    app.state.rag_chain = create_rag_chain(retriever).with_config(
        callbacks=[CallbackHandler()]
    )
    log.info("RAG chain ready.")
    yield


app = FastAPI(lifespan=lifespan)


def _to_source(index: int, doc: Document) -> Source:
    return Source(
        index=index,
        source=doc.metadata["source"],
        page=doc.metadata.get("page"),
        chunk_id=doc.metadata["chunk_id"],
    )


@app.get("/health")
def get_health():
    return {"status": "ok"}


@app.post("/query")
def post_query(query_request: QueryRequest, request: Request) -> QueryResponse:
    try:
        result = request.app.state.rag_chain.invoke(query_request.question)
    except ConnectionError as e:
        log.error("Could not reach Ollama. Is `ollama serve` running? %s", e)
        raise HTTPException(
            status_code=503,
            detail="LLM backend unavailable. Try again later.",
        ) from e
    except ollama.ResponseError as e:
        log.error("Ollama returned an error (status %s): %s", e.status_code, e.error)
        raise HTTPException(
            status_code=502,
            detail="LLM backend returned an error.",
        ) from e

    # Only the extracts the answer cites, in the order they're first cited.
    # Citations to extracts that don't exist are dropped.
    docs = result["docs"]
    return QueryResponse(
        answer=result["answer"],
        sources=[
            _to_source(i, docs[i - 1])
            for i in cited_indices(result["answer"])
            if 1 <= i <= len(docs)
        ],
    )


@app.get("/ready")
def check_if_ready():
    try:
        ollama_response = ollama.Client().list()
    except ConnectionError as e:
        log.error("Could not reach Ollama. Is `ollama serve` running? %s", e)
        raise HTTPException(
            status_code=503,
            detail="LLM backend unavailable. Try again later.",
        ) from e

    ollama_available_models = {m.model for m in ollama_response.models}
    model_name = GenerationConfig().model_name
    if ":" not in model_name:
        model_name = f"{model_name}:latest"

    if model_name not in ollama_available_models:
        log.error(
            "Model %r not pulled in Ollama. Run `ollama pull %s`.",
            model_name,
            model_name,
        )
        raise HTTPException(
            status_code=503,
            detail="Model not found.",
        )

    return {"status": "ready"}
