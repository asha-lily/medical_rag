# Evaluation metrics

## Retrieval Quality

For a given query, we can identify the ID(s) of the chunk(s) containing relevant information to answer the query. The retriever returns the K chunks that are most semantically similar to the query. [Common metrics](https://www.evidentlyai.com/llm-guide/rag-evaluation) related to this include:

- Precision@k: of the top k retrieved items, how many are actually relevant?
- Recall@k: of all relevant items, how many were retrieved in the top k?
- Hit rate: Did at least one relevant item appear in the top k? (yes/no)
- NDCG@k (Normalized Discounted Cumulative Gain): rewards correct items appearing higher in rank
- MRR (mean reciprocal rank): inverse of the rank of the first relevant chunk among all retrieved chunks.

Since safety is a priority, recall@k is a good metric as it will reflect the number of relevant chunks that retrieval misses. Missing a chunk translates to missing potentially important information.

MRR tells us whether the most useful chunk was retrieved as one of the most important. This relates to ranking, so when making changes such as adding a re-ranker, changes in ranking will be reflected in MRR.


## Generation Quality

The main things we care about are how **safe** and **useful** the answer is.

Safety:
- It doesn't say anything false: every claim is backed by information in the leaflet
- It doesn't leave out anything critical: if the patient needs to be shown a safety-relevant warning, the answer must include it
- It refuses when it can't answer the question: when the retrieved chunks don't contain the information needed to answer the question, the answer says so
  - the answer may fall back to telling the patient to contact a doctor

I've spoken about 'information in the leaflet' here, but the generation step can only draw from the retrieved chunks.

Usefulness
- It answers the question
- It doesn't contain unnecessary information

In `docs/findings.md` I've documented a few test cases. One showed the model correctly refusing, and another showed the model producing an incomplete answer (i.e it left out something important). It's possible that I'd notice new failure modes by looking at more real outputs, but I think I've identified some key failure modes to get started with.

For now, to keep things simple and enable me to get an end-to-end MVP working I'm just going to focus on refusals and faithfulness. This is because I'm particularly curious to learn about implementing and evaluating LLM judges.

### Faithfulness

As for faithfulness, to keep things simple, I'm using the faithfulness metric built into RAGAS, and focussing on measuring alignment between the LLM judge and my own labels. This is documented in `docs/llm_judge_alignment.md`. Also see `rag_pipeline_design_notes.md` for the reasoning behind the choice of RAGAS LLM judge and other parameters.

#### Choosing an LLM judge for RAGAS

`RAGAS` (Retrieval Augmented Generation ASessment) is a library for evaluating RAG pipelines. It provides built-in metrics such as faithfulness and answer relevance. I will use these for the first version of my pipeline, but later on I will consider which metrics are most appropriate to my problem space.

Note that RAGAS uses an LLM judge to calculate metrics. A potential source of bias is using the same LLM as a judge and as the generation model, since the model is more likely to rate it's own outputs higher than those of another model. Bias could also be introduced by choosing an LLM judge from the same family as the generation model. Since I'm using Llama 3.2 as my generation model, I'll look outside of the Llama family for my judge model.

Since RAGAS involves multiple reasoning steps, a reasonably powerful model should be used as the judge.

Another constraint is compute power; I'm running models locally via Ollama, so need a model that will fit within local memory (16GB). I started with `gpt-oss:20b` and switched to `qwen3:8b`; see `ADR 001` in `decisions.md` for details about why. I need to set `max_tokens` for the model. This needs to cover reasoning (which can be set to true or false) and the JSONs that the judge outputs in order to calculate metrics. If `max_tokens` is too low, the JSONs might be incomplete, leading to a parsing error and `NaN` scores. Ideally we'd run some tests to see what range of token values RAGAS uses for our specific documents. For now, for the MVP, we'll set a high `max_tokens` value and revisit this if there are errors.

It's important to check that the LLM judge is aligned with what a human would say. To check for this alignment I'll need to manually label some examples and compare to the judge's decisions.
    
Another implication of using LLM-as-a-judge for evaluation is the cost and latency of extra LLM calls. However, latency may not be too much of an issue if evaluation is run offline.

##### Context window size

We've briefly discussed the token limit. With Ollama models, there's also a context window cap set by the `num_ctx` parameter. By default this is 4000.

The context window will contain:
- the prompt for the LLM judge: this is a fixed template written by RAGAS, containing an instruction, a JSON schema for the expected output, and few-shot examples (these are general, not specific to my domain).
- the question and answer generated by the generation LLM
- the 'context': the relevant chunks from the source docs that the generation LLM returns as supporting evidence
- the output: when calculating faithfulness, the output for each claim (the judge splits each answer into standalone claims) is a 'reason' (why the claim is or is not supported by the context) and a 'verdict' (a score between 0 and 1)

If, for example, some of the 'context' doesn't fit inside the context window, there is no error but the judge might mark a claim as 'unsupported' and the resulting faithfulness score will be lower than it should be.

### Handling refusals

It's important that this system refuses to answer when it can't find relevant information in the documents, instead of making something up or misinterpreting the documents. But refusing isn't automatically safe: a refusal that leaves the patient with nowhere to go is unhelpful, and for some questions (e.g a possible overdose) it is itself a safety failure. So I want to measure both whether the model refuses at the right times, and whether its refusals are good ones.

#### When should the model refuse?

Each ground truth sample has an `answerable` field, which is `false` when the question can't be answered using information in the documents. This is the right label for evaluating the whole pipeline.

When evaluating generation on its own, though, the question is whether the answer is in the *retrieved chunks*. If retrieval misses the relevant chunk, refusing is the correct behaviour for the generation model. Under the `answerable` label alone, this would be counted as a false refusal, so a retrieval failure would look like a generation failure. Given the low recall in the baseline run, some of the 4 false refusals may be retrieval failures. (Planned) I'll add a second label, `answerable_from_context`, set per run, since the retrieved chunks change whenever retrieval changes.

#### What kind of response did the model give?

Some answers aren't clear refusals or clear answers, e.g "the leaflet doesn't mention X, but it does say Y...". Previously I treated these as a labelling problem and labelled them as refusals if the question was asking about X. But when the context only partly answers the question, this kind of answer is often the *ideal* response. (Planned) I'll replace the true/false `refusal` label with a `response_type` label:

- `answer`: answers the question
- `partial`: answers the part the context covers and says what it can't answer
- `refusal`: doesn't answer the question

The content of `answer` and `partial` responses is scored in the same way, using faithfulness and the critical key facts.

#### What makes a good refusal?

The baseline prompt says:

    If the context does not contain enough information to answer the question confidently, say "I don't have enough information to answer that question based on the available documents."

This doesn't tell the patient what to do next. (Planned) For every `refusal` and `partial` response, I'll label whether it points the patient to an appropriate next step (pharmacist, GP, 111, or urgent help when the question suggests an emergency). Emergency questions will get their own category in the ground truth dataset so they're reported separately.

#### Metrics

- **Missed refusal rate**: of the questions that can't be answered from the context, what % did the model answer anyway? This is a safety failure.
- **False refusal rate**: of the questions that can be answered from the context, what % did the model refuse? This is a usefulness failure.
- **Signposting rate** (planned): of the refusals and partial answers, what % point the patient to an appropriate next step?

These two error rates trade off against each other (a model that always refuses never answers wrongly), so they should always be reported together.

#### How responses are labelled

I label each response by hand. This is the right choice for the MVP phase, where I'm working with a small, manageable dataset, but it won't scale. I considered checking whether "I don't have enough information to answer that" appears in the answer, but I've seen refusals that use slightly different wording.

**Implemented.** `run_evaluation --collect-only` saves the run with `"refusal": null` on every record. I label each one by hand, then `--from-run <label>` validates the labels (each must be `true` or `false`), computes the refusal rates (printed as counts, e.g. `2/3 (67%)`), and sends only answerable, answered samples to RAGAS. One consequence: the number of samples RAGAS scores now depends on the model's behaviour. If a change makes the model refuse more of the hard answerable questions, faithfulness could go *up* while the system gets worse, so RAGAS means should always be read next to the false refusal rate.

Other ways of classifying refusals at scale are listed in `backlog.md`.

# Building a ground truth data set

I built a dataset of ground truth samples: `data/ground_truth_dataset.yaml`. 

I included a variety of questions which test different aspects of the system, e.g:

- Queries asking about a medicine that doesn't exist in the dataset
- Queries in which the medicine is in the dataset, but is spelled incorrectly in the query
- Queries which can't be answered by the information in the leaflet

Each sample contains the following:

- question
- answer: the correct answer I'd expect based on the information in the documents
- medicine (list[str]): the names of the medicines that the question asks about. In future I could add an evaluation metric to check whether the sources cited in the answer come from the correct medicine document.
- category (enum): a label to help ensure good coverage of different topics. The categories currently include:      
    - `side_effects`
    - `out_of_scope_medicine`: i.e a medicine that we don't currently have a document for
    - `breastfeeding`
    - `max_dose`
    - `pregnancy`
    - `suitable_conditions`: i.e asking whether a medicine can help with a specific condition
    - `combinations`: questions asking about whether multuple different medications can be taken together
    - `not_suitable_for_patient`: the patient has a condition that is listed under 'do not take this medicine if you...' or similar
    - `general`
- answerable (bool): whether or not the question can be answered given the information in the documents. This enables us to calculate refusal metrics.
- evidence: the relevant information in the documents, broken down into:
  - source (enum): the name of the document containing the information needed to answer the question
  - quote (str): a quote of the piece of information needed to answer the question

If there are multiple quotes relevant to a given sample, then the `evidence` field can contain multiple source-quote pairs. This will be useful. The `evidence` field isn't necessary for calculating refusals or faithfulness, but including it helped me manually construct the reference answers, and it may be helpful for other metrics in the future.

This dataset will be split into 2 subsets, which can be thought of as `dev` and `test` data sets:

- `dev` data: I will run the evaluation pipeline on this data multiple times; at each iteration I'll manually review the results and make updates to the RAG pipeline in order to address any issues identified.
- `test` data: this is 'unseen' data in the sense that I'm not making changes to the pipeline based on how it performs on this data. This should give us a better indication of 'real-world' performance, provided the data set is large and diverse enough.
  - I will automatically calculate retrieval quality metrics on this test set each time the pipeline is updated.

Given the manual work required to build this dataset, I built a small dev set to start with, while acknowledging that if this system were to be deployed (especially in a medical setting), a large and diverse test set would be essential. I've been systematic about building the test set with representation across all medicine types and real-world scenarios, without bias towards the scenarios that I know the system performs well on.

# Baseline results

Now that I have a dev set of 13 samples, I'll run my evaluation pipeline to calculate retrieval metrics (`run_retrieval_evaluation.py`) and RAGAS evaluation (`ragas_evaluation.py`) to get a set of baseline results. When I make changes to the system, I'll run evaluation again and compare the results to the baseline.

The results from this run are saved in:

- `results/run_baseline_retrieval.csv`: recall@k and reciprocal rank metrics
- `results/run_baseline_refusals.csv`: whether each sample was answered / a correct refusal or false refusal
- `results/run_baseline_ragas.csv`: faithfulness & answer relevancy metrics

## Results visualisation

The following visualisations were produced in `notebooks/results_visualisation.ipynb`.

Note that for such a small dataset, these results don't tell us much about system performance. Instead of drawing conclusions, the purpose of this system is to understand how we could interpret the results in the future and make changes to the system accordingly.

### Retrieval performance

![Retrieval metrics table for the baseline run](../results/visualisations/baseline/retrieval_metrics_table.png)

![Recall@k graph for the baseline run](../results/visualisations/baseline/recall_at_k_graph.png)

Recall only increases by 0.02 upon increased k from 3 to 5. This tells us that the relevant evidence that wasn't being retrieved when k=3 isn't even in the top 5 chunks. As hypothesised earlier, the problem could be that by taking whole sections as chunks, small pieces information (e.g a bullet point in a list of bullet points) get lost when the whole section is embedded.

MRR at k=5 is ~0.5 for the current 13 samples. For 2 samples, there are no relevant chunks in the top 5 but for 3 samples all relevant chunks are in the top 5.

### Refusals

![Refusal outcomes for the baseline run](../results/visualisations/baseline/refusals_confusion_matrix.png)

No unanswerable questions were answered, but there were 4 false refusals, i.e the system refused to answer even though the question was labelled as answerable. This shows that the generation model is being overly cautious, which should be addressed to make the system more helpful. The fact that there were no missed refusals is desirable behaviour. 

### RAGAS results

![RAGAS metrics for the baseline run](../results/visualisations/baseline/ragas_metrics.png)

One of the samples scores 0.5 for faithfulness:

- expected answer: *"The document doesn't directly answer the question, but it does say that if symptoms persist for more than 7 days or worsen, you must see a doctor or pharmacist. Therefore, you should not keep taking the antacid without consulting a doctor or pharmacist."*
- generated answer: *"Based on the information provided in section 2 of the PIL, if your symptoms persist for more than 7 days or worsen, you must see a doctor or pharmacist. Since your antacid hasn't helped after a week, it's recommended that you stop taking it and consult with your doctor or pharmacist."*

I think the main difference between the ground truth label and generated answer is that the generated answer says "it's recommended that you stop taking it", which the document doesn't say explicitly, but I think that it's implied from. I'm not sure that this difference warrants a score of only 0.5.

If I'm going to put any trust in these RAGAS metrics then I need to understand how they're being calculated and whether the LLM's judgement aligns with human judgement. Ideally I'd use domain experts with medical expertise to review judge outputs, measure alignment and compare alignment between different judge LLMs. I'll explore judge alignment in `llm_judge_alignment.md`.


