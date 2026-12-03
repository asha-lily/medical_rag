import logging

import ollama
from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

from rag_pipeline.config import RAGASConfig

log = logging.getLogger(__name__)


class _LogTokenCounts(BaseCallbackHandler):
    """Log Ollama's token counts for each judge call."""

    def on_llm_end(self, response, **kwargs):
        meta = response.generations[0][0].message.response_metadata
        log.info(
            "Judge call: prompt_eval_count=%s, eval_count=%s",
            meta.get("prompt_eval_count"),
            meta.get("eval_count"),
        )


def _make_ragas_llm(config: RAGASConfig) -> LangchainLLMWrapper:
    """Wrap a Langchain chat Ollama model in a RAGAS LLM interface."""
    return LangchainLLMWrapper(
        ChatOllama(
            model=config.model_name,
            num_predict=config.max_tokens,
            temperature=config.temperature,
            reasoning=config.reasoning_level,
            num_ctx=config.context_window,
            callbacks=[_LogTokenCounts()],
        )
    )


def _build_metrics(ragas_config: RAGASConfig) -> list:
    """Return RAGAS metrics configured to use the local Ollama judge."""
    return [Faithfulness(llm=_make_ragas_llm(ragas_config))]


def require_ollama_model(model_name: str) -> None:
    """Fail fast if Ollama isn't running or the model hasn't been pulled."""
    try:
        ollama.Client().show(model_name)
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise RuntimeError(
                f"Ollama model {model_name!r} not found. Run `ollama pull {model_name}`."
            ) from e
        raise
    except ConnectionError as e:
        raise RuntimeError("Can't reach Ollama. Is `ollama serve` running?") from e


def evaluate_rag_samples(
    samples: list[dict],
    ragas_config: RAGASConfig | None = None,
):
    """Run RAGAS faithfulness on a list of collected RAG outputs.

    Each sample dict must have:
        question  (str)
        answer    (str)
        contexts  (list[str])   — the retrieved chunk texts
    """
    if ragas_config is None:
        ragas_config = RAGASConfig()

    require_ollama_model(ragas_config.model_name)

    ragas_samples = [
        SingleTurnSample(
            user_input=s["question"],
            response=s["answer"],
            retrieved_contexts=s["contexts"],
        )
        for s in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)

    run_config = RunConfig(
        timeout=ragas_config.timeout_seconds,
        max_workers=ragas_config.max_workers,
    )
    metrics = _build_metrics(ragas_config)
    log.info("Running RAGAS on %d samples with %d metrics.", len(samples), len(metrics))
    return evaluate(dataset, metrics=metrics, run_config=run_config)
