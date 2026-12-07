# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG pipeline that answers questions about UK patient information leaflets (PILs), a set of 10 over-the-counter medicine leaflet PDFs in `data/PILs/`. It is an exploratory learning project, not a production system. The focus is on evaluation and on getting the model to admit when it doesn't know, rather than hallucinating. The roadmap (README.md) goes on to add a second retriever over clinical guidelines, then agentic routing between the two.

## Commands

Everything runs through `uv`; run the modules from the repo root with `-m`.

```bash
uv sync                      # install deps (Python 3.12)
pre-commit install           # one-time: ruff lint+format and nbstripout on commit

# Requires a running Ollama server (`ollama serve`) with `llama3.2` (generation)
# and `qwen3:8b` (RAGAS judge) pulled.
uv run python -m rag_pipeline.run_indexing                 # parse → chunk → embed → Chroma
uv run python -m rag_pipeline.run_rag "<question>"
uv run python -m rag_pipeline.run_evaluation --label <name> --collect-only  # writes results/run_<name>.json with "refusal": null
# hand-label every record's "refusal" as true/false, then:
uv run python -m rag_pipeline.run_evaluation --from-run <name>              # retrieval, refusal and RAGAS metrics
uv run python -m rag_pipeline.run_evaluation --from-run <name> --skip-ragas # retrieval + refusal metrics only

uv run ruff check . && uv run ruff format .
uv run --with pytest pytest tests/
uv run --with pytest pytest tests/test_retrieval_metrics.py::test_name
```

## Gotchas and decisions

- All tunable settings (chunk size, embedding model, k, LLM names, RAGAS judge settings) live as dataclasses in `rag_pipeline/config.py`; add new ones there.
- `run_indexing` **does not rebuild an existing store**. After changing parsing, chunking or embedding, delete `PIL_docs_vector_store/` and re-index. (`chroma_db/` is an older, gitignored store; ignore it.)
- Docling is forced onto the CPU because MPS doesn't support float64.
- `Medicine: …` / `Section: …` lines are prepended to each chunk's `page_content`, so they are embedded and are part of the text that evidence quotes are matched against.
- BGE's `EmbeddingModelConfig.query_instruction` goes on **queries only, never documents**. Use `retrieve()` / `DocumentRetriever`, which handle this.
- The ground truth set `data/ground_truth_dataset.yaml` is gitignored. Entries whose quotes start with `TODO` are skipped.
- Retrieval metrics are **fact-level, not chunk-level**: an evidence item counts as retrieved if a chunk from the same `source` contains its quote after `normalise()`. This avoids double-counting quotes duplicated by chunk overlap. Evidence that can't be found in the index is recorded in the run and excluded from metrics.
- `refusal` labels are set by hand, not by a model. Refusal metrics and RAGAS refuse to run until every label is a strict bool. Only answerable questions labelled `refusal: false` are sent to RAGAS.
- RAGAS runs Faithfulness only (AnswerRelevancy was dropped; see ADR 004 in `docs/decisions.md`). `max_workers` is kept low on purpose for laptop hardware.
- `openfda_drug_labels/` is a separate, not-yet-wired-in script set that uses bare imports (`from config import …`), so run it from inside that directory.
