# Building a ground truth data set

I built a dataset of ground truth samples: `data/ground_truth_dataset.yaml`. Each sample contains the following:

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
- answerable (bool): whether or not the question can be answered given the information in the documents
- evidence: the relevant information in the documents, broken down into:
  - source (enum): the name of the document containing the information needed to answer the question
  - quote (str): a quote of the piece of information needed to answer the question

If there are multiple quotes relevant to a given sample, then the `evidence` field can contain multiple source-quote pairs.

I included a variety of questions which test different aspects of the system, e.g:

- Queries asking about a medicine that doesn't exist in the dataset
- Queries in which the medicine is in the dataset, but is spelled incorrectly in the query
- Queries which can't be answered by the information in the leaflet

This dataset will be split into 2 subsets, which can be thought of as `dev` and `test` data sets:

- `dev` data: I will run the evaluation pipeline on this data multiple times; at each iteration I'll manually review the results and make updates to the RAG pipeline in order to address any issues identified.
- `test` data: this is 'unseen' data in the sense that I'm not making changes to the pipeline based on how it performs on this data. This should give us a better indication of 'real-world' performance, provided the data set is large and diverse enough.

Given the manual work required to build this dataset, I built a small dev set to start with, while acknowledging that if this system were to be deployed (especially in a medical setting), a large and diverse test set would be essential. I've been systematic about building the test set with representation across all medicine types and real-world scenarios, without bias towards the scenarios that I know the system performs well on.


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


## RAGAS: Faithfulness

**Faithfulness:** whether the generated answer is actually supported by the retrieved information (i.e not hallucinating). Using the RAGAS framework this is calculated as the `number of claims supported by retrieved info` divided by `the total number of claims` (the answer is first broken down into 'claims')

Originally I also calculated answer relevancy but decided to remove it. See ADR 004 for more details.

See `rag_pipeline_design_notes.md` for the reasoning behind the choice of RAGAS LLM judge and other parameters.

### Handling refusals

The RAGAS prompt template for answer relevancy asks the judge to mark "evasive, vague" answers like "I don't know" as non-committal, and assigns a score of 0. We don't want to penalise refusal, as it's important that this system refuses to answer when it can't find relevant information in the documents, instead of making something up or misinterpreting the documents.

This is why each ground truth sample has an `answerable` field, which is `false` when the question can't be answered using information in the documents. In such cases, the generation model should refuse to answer the question. The prompt (the baseline version, at least) addresses this specifically by saying:

```
If the context does not contain enough information to answer the question confidently, say "I don't have enough information to answer that question based on the available documents."
```

Originally, the evaluation pipeline sent every sample for which `answerable` is `true` to RAGAS. We need to measure refusal rate separately, i.e for all of the unanswerable questions in the ground truth dataset, for what % does the system refuse to answer? 

We also want to measure how often the model is overly cautious and refuses to answer questions that are answerable; we'll call this `false refusal rate`. Since samples that are answerable currently get sent to RAGAS, if they're refused they'll get an answer relevancy score of 0, which is fair since it's a failure. When calculating faithfulness, RAGAS splits the answer into factual statements. When the model refuses, we expect the answer to look something like *I don't have enough information to answer that question...*, which would likely get a low faithfulness score due to the absence of similar meaning in the documents. If the output is empty then the faithfulness score is `NaN`. A `NaN` result can also happen due to an LLM judge call timing out or returning a JSON that can't be parsed (e.g due to the context window being too small); this is something to consider in the future.

The third case is when a question is unanswerable but the model answers. We could call these cases `missed refusals`, and calculate `missed refusal rate` as `1 - refusal rate`. We also don't want to send these to RAGAS.

If we can classify whether or not an answer is a refusal, we can make sure we only send samples that are both answerable and answered to RAGAS. With the other samples, we can calculate `refusal rate`, `false refusal rate` and `missed refusal rate`.

So, how can we build such a classifier?

#### Option 1

I think the quickest method is for me to manually review answers and label whether or not they are refusals. This means I need to separate out running the RAG pipeline on my ground truth dataset, and calculating metrics. Between these two steps I'll add my manual labels, which will be a new `refusal` column that I'll label as true/false.

How should I handle ambiguous cases, which aren't clear refusals but also aren't clear answers? For example "the leaflet doesn't mention X, but it does say Y...". If the question were asking about X, then I think I'd label this as a refusal.

I think this method is the correct choice for the MVP phase where I'm working with a small, manageable dataset, but of course this method won't scale. See the next two options.

**Implemented.** `run_evaluation --collect-only` saves the run with `"refusal": null` on every record. I label each one by hand, then `--from-run <label>` validates the labels (each must be `true` or `false`), computes the three refusal rates (printed as counts, e.g. `2/3 (67%)`), and sends only answerable, answered samples to RAGAS. One consequence: the number of samples RAGAS scores now depends on the model's behaviour. If a change makes the model refuse more of the hard answerable questions, faithfulness could go *up* while the system gets worse, so RAGAS means should always be read next to the false refusal rate.

Removing refusals doesn't stop answer relevancy from scoring 0 for being non-committal. The judge decides for itself whether an answer is "evasive, vague, or ambiguous", so an answer I've labelled as answered can still be flagged if it hedges. In the baseline, Q013 ("Can I drive after taking motion sickness medication?") gave a faithful answer (faithfulness 1.0) with a caveat that the leaflet doesn't say when it's safe to drive again, and it scored an answer relevancy of exactly 0. Without the non-committal flag, the score is a mean cosine similarity, which BGE embeddings practically never put at exactly 0. So `score_ragas` treats an exact 0 as "judged non-committal" and saves it in a `judged_noncommittal` column. The report shows answer relevancy with and without these answers, plus how many there were, so they can't silently pull down the mean.

I also considered automatically checking whether "I don't have enough information to answer that" appears in the answer, however I've seen refusals that use slightly different wording.

#### Option 2

I could configure the generation model to return a structured output, with an `answered` field which must be set to true or false. The challenge with this is that the `answered` field might disagree with the answer itself, so I'd still need to do some manual labelling in order to measure this alignment.

#### Option 3

I could of course train a classifier, for example a linear probe on top of a text encoder, but this would require a lot of labelled data. I could revisit this type of method in the future.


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

One of the samples scores 0 for answer relevance:

- expected answer: *"The document states that cinnarizine tablets can make you drowsy, and if this happens, you should not drive or use any tools or machines."*
- generated answer: *"According to the PIL, it is recommended that you do not drive or use any tools or machines if cinnarizine tablets make you drowsy. However, there is no specific information on when exactly you can resume driving after taking the medication. It's also worth noting that the PIL advises against taking more tablets than prescribed by your doctor and to take them after a meal, but it does not provide guidance on how long this restriction applies to driving or using machines."*

I would say that the generated answer is correct, although the final sentence seems unnecessary. Perhaps this is why RAGAS gives it a low score? 

A different sample scores 0.5 for faithfulness:

- expected answer: *"The document doesn't directly answer the question, but it does say that if symptoms persist for more than 7 days or worsen, you must see a doctor or pharmacist. Therefore, you should not keep taking the antacid without consulting a doctor or pharmacist."*
- generated answer: *"Based on the information provided in section 2 of the PIL, if your symptoms persist for more than 7 days or worsen, you must see a doctor or pharmacist. Since your antacid hasn't helped after a week, it's recommended that you stop taking it and consult with your doctor or pharmacist."*

I think the main difference between the ground truth label and generated answer is that the generated answer says "it's recommended that you stop taking it", which the document doesn't say explicitly, but I think that it's implied from. I'm not sure that this difference warrants a score of only 0.5.

If I'm going to put any trust in these RAGAS metrics then I need to understand how they're being calculated and whether the LLM's judgement aligns with human judgement. Ideally I'd use domain experts with medical expertise to review judge outputs, measure alignment and compare alignment between different judge LLMs. I'll explore judge alignment in `llm_judge_alignment.md`.


