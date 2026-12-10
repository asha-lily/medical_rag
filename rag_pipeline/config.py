import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = _PROJECT_ROOT / "results"
ALIGNMENT_RESULTS_DIR = RESULTS_DIR / "judge_alignment"

ReasoningSetting = bool | Literal["low", "medium", "high"] | None


def judge_file_name(judge_model: str) -> str:
    """A judge's model name made safe for use in a file name.

    Ollama names contain ':' and can contain '/', so anything outside
    [A-Za-z0-9._-] is replaced with '-' (e.g. qwen3:8b -> qwen3-8b).
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", judge_model)


@dataclass
class PILDocsConfig:
    docs_dir: Path = _PROJECT_ROOT / "data" / "PILs"


@dataclass
class ChunkingConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 150


@dataclass
class EmbeddingModelConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    normalize_embeddings: bool = True
    query_instruction: str = "Represent this sentence for searching relevant passages: "


@dataclass
class VectorStoreConfig:
    vector_store_name: str = "PIL_docs_vector_store"


@dataclass
class RetrievalConfig:
    k_chunks_to_retrieve: int = 5


# The citation rules must match cited_indices and strip_citations in
# generation.py, and "extracts" are the numbered blocks built by _format_context.
# Both prompts are LangChain templates, so a literal { or } must be written as {{ or }}.
_SYSTEM_PROMPT = """You are a helpful assistant that answers questions about over-the-counter medicines using extracts from UK patient information leaflets (PILs).

Answer the question using only the context provided below. If the context does not contain enough information to answer the question confidently, say "I don't have enough information to answer that question based on the available documents."

Do not make up information or draw on knowledge outside the provided context.

Citing sources:
- After each sentence that uses information from an extract, add that extract's number in square brackets, e.g. [2].
- If a sentence uses more than one extract, write each number separately, e.g. [1][3].
- Only cite extracts you actually used.
- Don't write a list of sources, file names or page numbers. These are added automatically.
- Don't add a citation to the "I don't have enough information..." reply.

Example:
Question: Can children take this medicine?
Answer: Children under 12 should not take these tablets [2]. Adults can take one or two tablets every 4 to 6 hours [1][2]."""

# Must contain the {context} and {question} placeholders.
_HUMAN_TEMPLATE = """Context:
{context}

Question: {question}"""


@dataclass
class GenerationConfig:
    model_name: str = "llama3.2"
    max_tokens: int = 1024
    temperature: float = 0.0
    system_prompt: str = _SYSTEM_PROMPT
    human_template: str = _HUMAN_TEMPLATE


@dataclass
class RAGASConfig:
    """Define which LLM to use for RAGAS evaluation."""

    model_name: str = "qwen3:8b"
    temperature: float = 0.0

    # Needs to cover judge reasoning & output JSONs
    max_tokens: int = 4096
    reasoning_level: ReasoningSetting = False
    context_window: int = 9000

    # Number of requests that can be processed in parallel is limited by my laptop's processing power
    max_workers: int = 1
    timeout_seconds: int = 200
