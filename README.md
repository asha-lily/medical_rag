This project is a work in progress.

This project builds a RAG pipeline for UK medicine leaflets.

### Disclaimer

*It's crucial to note that the aim of this project is not to build a fully functional, safe system that can be relied on, but rather to explore the challenges associated with applying RAG and agentic behaviour to a relatively simple and constrained health-related problem space.*

# Repository structure

```
rag_cc/
├── rag_pipeline/                     # Source code for the pipeline and its evaluation
│   ├── config.py                     # All settings: chunking, embedding, retrieval, generation and judge
│   ├── parse_documents.py            # PDF → sections, using Docling's layout-aware parsing
│   ├── chunking.py                   # Sections → chunks, with medicine name and section heading added
│   ├── vector_store.py               # Build a Chroma vector store
│   ├── retrieval.py                  # Embeds a query and returns the top-k chunks
│   ├── generation.py                 # Prompt and LLM chain that answers from the retrieved chunks, with citations
│   ├── run_indexing.py               # Entry point: parse, chunk, embed and store the leaflets
│   ├── run_rag.py                    # Entry point: answer a single question
│   ├── ground_truth_data_set.py      # Loads and validates the ground truth set
│   ├── retrieval_metrics.py          # Recall@k and MRR, matched on evidence quotes
│   ├── refusal_metrics.py            # Refusal outcomes and rates, from hand-labelled refusals
│   ├── ragas_evaluation.py           # RAGAS faithfulness, using a local judge
│   ├── run_evaluation.py             # Entry point: run the pipeline on the ground truth set and score it
│   ├── api/                          # FastAPI service (see docs/deployment.md)
│   └── judge_alignment/              # Building, labelling and scoring the judge alignment set
├── data/
│   ├── ground_truth_dataset.yaml     # Hand-labelled questions, evidence quotes and reference answers
│   └── judge_alignment_dataset.yaml  # Answers rated fully / minor / major unsupported, for judge alignment
├── docs/                             # See "Documentation" below
├── notebooks/                        # Exploration behind the design decisions
├── tests/                            # pytest unit tests
└── Dockerfile                        # Container for the API
```

# Documentation

| If you want to know… | Read |
|---|---|
| Why this project exists and how the leaflets were chosen | [`docs/project_intro.md`](docs/project_intro.md) |
| How each pipeline component was designed | [`docs/rag_pipeline_design_notes.md`](docs/rag_pipeline_design_notes.md) |
| How the system is evaluated, and the latest results | [`docs/evaluation.md`](docs/evaluation.md) |
| Why a decision was made, and what it replaced | [`docs/decisions.md`](docs/decisions.md) (decision records) |
| Whether the LLM judge can be trusted | [`docs/llm_judge_alignment.md`](docs/llm_judge_alignment.md) (working notes) and [`docs/faithfulness_rubric.md`](docs/faithfulness_rubric.md) (labelling guidelines) |
| How the API is served and monitored | [`docs/deployment.md`](docs/deployment.md) |
| What's planned next | [`docs/backlog.md`](docs/backlog.md) |

# About this project

I'm interested in how AI is being used in healthcare, and how it might be used in the future.

One such application is chatbots designed to answer health and medicine-related questions. These already exist.

This use-case initially struck me as very risky, and in need of very thorough evaluation and strict guardrails to minimise potential harm to users. Returning the wrong dose, or hallucinating a seemingly minor detail could be deadly. As chatbots become agentic, with access to tools and the ability to autonomously carry out multiple actions, the risks multiply, and observability and evaluation need to keep up.

My curiosity about the potential benefits of using AI in healthcare, and the challenges of doing this safely, motivates this project. 

I'd like to build an agentic RAG system in which the retrieval step has access to patient information leaflets (PILs). These are the leaflets inside every pack of medicine sold in the UK.

A system like this could be useful to the average person who may have over-the-counter medicines at home or in their bag but without the original information leaflet.

# Project roadmap

I'm setting out with the following plan:

- [x] Build a simple RAG pipeline that can answer questions by retrieving relevant information from patient information leaflets.
- [x] Evaluate this pipeline on basic metrics, including using RAGAS with an LLM judge to evaluate faithfulness and answer relevancy.
- [x] Build a FastAPI service to run question-answering, containerise with Docker and monitor with Langfuse.
- [x] Measure alignment between the RAGAS LLM judge and human labels. 
- [ ] Add tests, prompt & experiment tracking

## Potential future work

`backlog.md` documents a more detailed breakdown of potential improvements to the current system. The main ones are:

- [ ] Compare different LLM judges.
- [ ] Iteratively make improvements to the system based on the evaluation results.

Longer-term ideas include:

- [ ] Build a second retriever with access to a vector store of medical guideline documents. 
    - Where PILs address the question of 'how to take a medicine safely', guidelines address 'what's the right treatment or care'
    - Providers of guidelines include [sign](https://www.sign.ac.uk/guidelines/pharmacological-management-of-migraine/) & the [WHO](https://www.who.int/publications/who-guidelines)
- [ ] Give an agent access to both retrievers (PIL & guidelines) and let it choose which to use for a given question (i.e routing). Measure routing accuracy.
    - The user could then ask a question such as "My doctor prescribed amlodipine for high blood pressure. Why this medicine, and how should I take it?" The "why" is in the guideline; the "how" is in the PIL.
- [ ] Add more complex agentic behaviour, e.g provide access to tools, enable the agent to ask clarifying questions, plan sub-queries etc.

A key thing to measure will be whether the agent admits when it doesn't have the relevant information to answer the question, since hallucinating an answer puts the user at great risk in this domain. The system should also return citations with every answer.

# About the dataset

See `data/PILs`. I'm starting off with a set of 10 PILs for 10 common over-the-counter medicines.

An important note at this stage is that there's a lot of variety in the format of PILs from different providers. To build a robust RAG system I would want to sample from a diverse range of formats and make sure the parsing step works for all of them. For the MVP stage of this project I'm intentionally using a small dataset so that I can inspect them manually, and while I've tried to select a range of PIL formats, the small dataset size means that this diversity will be limited.

For more details on the dataset and the plan for this project, see `docs/project_intro.md`.

# Setup

1. Install dependencies (creates the virtual environment):

       uv sync

2. Install the pre-commit hooks (one-time, per clone):

       pre-commit install

Ruff now runs automatically on staged files at every commit.

3. Install [Ollama](https://ollama.com/download) (e.g. `brew install ollama` on macOS) and pull the models used for generation and evaluation:

       ollama pull llama3.2

       ollama pull qwen3:8b

Make sure the Ollama server is running (open the Ollama app, or run `ollama serve`) before running the RAG pipeline or evaluation.

## Running Indexing and question-answering

`uv run python -m rag_pipeline.run_indexing`

Once you've built the vector store of document chunks, you can generate an answer to your query:

`uv run python -m rag_pipeline.run_rag "<question>"`

## Running the evaluation

Evaluation runs the pipeline on every question in the ground truth set, then scores retrieval, refusals and RAGAS faithfulness. The ground truth set (`data/ground_truth_dataset.yaml`) isn't included in the repo.

1. Collect a run. This answers every question and saves the retrieved chunks and answers to `results/run_<label>.json`:

       uv run python -m rag_pipeline.run_evaluation \
         --label <label> --collect-only

2. Label refusals by hand. In the run file, set each record's `refusal` to `true` if the model declined to answer and `false` if it answered. Scoring won't run until every record is labelled.

3. Score the run. This calculates recall@k, MRR and refusal outcomes, then sends the answered questions to the RAGAS judge (`qwen3:8b`) for faithfulness. Results are saved as CSVs in `results/`:

       uv run python -m rag_pipeline.run_evaluation --from-run <label>

   Add `--skip-ragas` to calculate only the retrieval and refusal metrics, which is much faster.

## Measuring judge alignment

These commands check how closely the RAGAS judge's faithfulness scores match my own labels in `data/judge_alignment_dataset.yaml`. See `docs/llm_judge_alignment.md` for the method.

1. Score the alignment dataset with the judge. The judge's scores and reasoning are saved to `results/judge_alignment/<judge>_<label>.json`:

       uv run python -m rag_pipeline.judge_alignment.run --label <label>

   `--model` and `--reasoning` override the judge settings in `RAGASConfig`, for comparing judges.

2. Measure alignment. This compares the judge's scores with the human labels and writes the metrics, a list of disagreements and a chart to `results/judge_alignment/`:

       uv run python -m rag_pipeline.judge_alignment.measure_alignment \
         --run <judge>_<label>

## Running the API with Docker (optional)

The question-answering service can also run as a FastAPI app inside a Docker container. Indexing still runs locally.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or `brew install --cask docker-desktop`), then open it so the Docker engine is running.

2. Build the vector store locally first (see above). The image copies in `PIL_docs_vector_store/`.

3. Build the image and start a container:

       docker build -t pil-rag .
       docker run --rm -p 127.0.0.1:8000:8000 \
         -e OLLAMA_HOST=http://host.docker.internal:11434 \
         pil-rag

   Ollama runs on your Mac, not in the container, so keep `ollama serve` running. `OLLAMA_HOST` tells the container where to find it.

4. Open http://localhost:8000/docs to send questions to the API. `/ready` checks that the container can reach Ollama.


# Baseline results

I built a ground truth data set of 13 samples (question-answer pairs). This is just for initial testing; I'd want a much larger, diverse dataset split into training & test subsets to evaluate the system before it goes anywhere near production. For more details, see `docs/evaluation.md`.

I built an evaluation pipeline (see `rag_pipeline/run_evaluation.py`) to calculate retrieval metrics, refusals and RAGAS faithfulness and ran it on my ground truth dataset to get a set of baseline results.

## Results visualisation

The following visualisations were produced in `notebooks/results_visualisation.ipynb`.

Note that for such a small dataset, these results don't tell us much about system performance. Instead of drawing conclusions, the purpose of this evaluation is to understand how we could interpret the results in the future and make changes to the system accordingly.

### Retrieval performance

![Recall@k graph for the baseline run](results/visualisations/baseline/recall_at_k_graph.png)

Recall only increases by 0.02 upon increasing k from 3 to 5. This tells us that the relevant evidence that wasn't being retrieved when k=3 isn't even in the top 5 chunks. As hypothesised during initial end-to-end testing (see `docs/findings.md`, test case 3), the problem could be that by taking whole sections as chunks, small pieces of information (e.g a bullet point in a list of bullet points) get lost when the whole section is embedded.

MRR at k=5 is ~0.5 for the current 13 samples. For 2 samples, there are no relevant chunks in the top 5 but for 3 samples all relevant chunks are in the top 5.

### Refusals

![Refusal outcomes for the baseline run](results/visualisations/baseline/refusals_confusion_matrix.png)

2 unanswerable questions were answered, and there was 1 false refusal, i.e the system refused to answer even though the question was labelled as answerable. For the missed refusals, I need to investigate what the model output, and whether the answer is potentially dangerous.

### RAGAS results

![RAGAS metrics for the baseline run](results/visualisations/baseline/ragas_metrics.png)

One sample scored 0 and another scored 0.5 for faithfulness. I need to look at the generated answers and each statement's score in order to understand why.

If I'm going to put any trust in these RAGAS metrics then I need to understand how they're being calculated and whether the LLM's judgement aligns with human judgement. Ideally I'd use domain experts with medical expertise to review judge outputs, measure alignment and compare alignment between different judge LLMs. As a first step, I've measured how closely the judge agrees with my own labels (below).

### Can the judge be trusted?

A faithfulness score is only useful if the judge marks an answer as unsupported when a human would. To check this, I built a small alignment dataset and compared the judge's scores (qwen3:8b) with my own labels. The full method and working notes are in [`docs/llm_judge_alignment.md`](docs/llm_judge_alignment.md).

**Method**

- I wrote a rubric ([`docs/faithfulness_rubric.md`](docs/faithfulness_rubric.md)) with three levels: fully supported, minor unsupported detail (e.g. harmless generic advice) and major unsupported or contradictory claim (e.g. a changed dose, or an interaction the leaflet doesn't mention).
- I took the 8 baseline answers to answerable questions that weren't refused, and wrote a minor and a major unsupported version of each. This gives 24 answers, 8 at each level.
- The judge's score is between 0 and 1, so I treat alignment as a yes/no question: an answer is flagged as unsupported if the judge scores it below 1. This matches a possible production rule of only showing answers that score 1.
- I also checked that each flagged answer was flagged for the right reason, i.e. that the judge marked the actual unsupported statement as 0, not some other statement.

**Results**

| Metric | Minor | Major | All unsupported |
|---|---|---|---|
| Recall: unsupported answers flagged | 8/8 | 8/8 | 16/16 |
| Recall: flagged for the right statement | 8/8 | 8/8 | 16/16 |

False positive rate (fully supported answers flagged): 0/8.

![Judge faithfulness scores grouped by my rating](results/visualisations/baseline/faithfulness_judge_alignment.png)

The judge caught every unsupported answer, always for the right statement, and didn't flag any of the fully supported answers. I'd treat this as "no failures found yet" rather than proof that the judge is reliable:

- **The sample is small.** With 8 answers per level, a perfect score still leaves a lot of uncertainty. Exact binomial 95% intervals put recall at somewhere between about 63% and 100% for minor or major answers alone (79% to 100% combined), and the false positive rate between 0% and about 37%. (The bootstrapped intervals in the metrics file are [1, 1], because a bootstrap can't vary when every sample has the same outcome.)
- **The test cases are probably easy.** Every unsupported answer adds something that isn't in the leaflet, which is the most obvious case for a faithfulness judge. Subtler errors would be a harder test, such as a dose that's slightly wrong, or a warning applied to the wrong age group.
- **The samples aren't independent.** All 24 answers come from the same 8 questions.
- **The judge can't separate minor from major.** Its verdicts are only 0 or 1 per statement, so it can't tell "not in the leaflet" from "contradicts the leaflet".

**Next steps**

- Compare other judges against the same labels, e.g. qwen3:8b with reasoning on, and a larger model if it fits in memory.
- Add harder, subtler unsupported answers, and more questions, so that the results can separate a good judge from a weaker one.