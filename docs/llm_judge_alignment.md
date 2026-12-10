## A recap of RAGAS scores

Let's first recap what happens before we reach the LLM judge:

- The user inputs a question
- The question is embedded, and we retrieve the top k most similar document chunks
- The generator LLM receives a prompt and the retrieved chunks (we refer to these as the context)
- The LLM judge receives the answer produced by the generator LLM, along with the context it received
- The LLM judge calculates faithfulness as outlined below

### Faithfulness

- the LLM judge splits the answer into short statements
- the LLM judge marks each statement with a 1 (supported by the context) or a 0 (not supported)
- the overall score for a sample is the fraction of its statements marked with a 1

## Measuring LLM-judge faithfulness alignment with human labels

I could mirror the LLM judge's working by labelling each individual statement as supported or unsupported. However, this relies on the judge breaking the answer into statements correctly (it's possible that it could miss statements). Also, if I'm comparing different LLM judges, they might split the answer into different statements, and it would be very time consuming to manually label each judge's statements for each sample. If I find that one judge is much better than the others overall, then I could manually label each claim to evaluate alignment more deeply, at least for the samples where I disagree with the judge.

Therefore, I've decided that for each sample I'll assign a faithfulness level from the following:
- fully supported
- minor unsupported detail
- major unsupported / contradictory claim

The judge's faithfulness score is between 0 and 1, so I can't compare it directly to my rating, but I can treat both of my 'unsupported' ratings as a single 'unsupported class', which makes this a binary classification problem. This decision, and the reason for splitting the 'unsupported' level in two, are explained in more detail in ADR 008.

Unsupported (minor or major) is the positive class, flagged if the judge score is below 1 (the judge can't distinguish between minor and major, as documented in ADR 008). This maps onto a potential production rule of only showing answers that score 1. I'll also check that the flagged statement is the unsupported one, by recording the unsupported text in each sample and matching it to the judge's statements.

## Tasks

### 1. Writing a rubric

If I'm going to be manually labelling answers with a `supported` rating, I need to first write some guidelines so that my ratings stay consistent over time. If someone else were reading this, a rubric also helps explain what the ratings actually mean.

I'll define each level, and provide examples to give more context. The rubric is in [`faithfulness_rubric.md`](faithfulness_rubric.md), in a file of its own so that changes to it show up in its git history, and so that the labelling app (`rag_pipeline/judge_alignment/label_app.py`) can display it.

### 2. Build the alignment dataset

As noted in ADR 005, I will start with the dev set and adapt it to meet the following criteria:

- coverage of all 3 levels; for example, to make a supported answer minor / major unsupported:
    - minor: add harmless generic advice
    - major: change a dose, add an interaction the leaflet doesn't mention, or contradict a warning
- all questions should be answerable & answered (so that we can calculate faithfulness)

For each sample, I need to record the following information in `data/judge_alignment_dataset.yaml`:
- id: a unique ID for this sample in the alignment dataset
- question_id: this should match the id of the corresponding ground truth dataset sample
- question
- perturbation: what I intentionally changed in the answer in order to test specific behaviour in the judge
- contexts: this field has `chunk_id` and `text` fields, containing the retrieved chunks for this question
- answer: what the generation LLM output
- rating: my rating of the faithfulness level
- unsupported_claims: for minor and major answers, the unsupported text, copied word for word from the answer (added later for step 4; see ADR 008)
- notes

I can automate producing these samples from the ground truth samples, then manually add my rating afterwards:
- load `results/run_citations.json`
- discard samples that don't have both `answerable: true` and `refusal: false`
- convert each of the remaining samples to the alignment ground truth format and write to `judge_alignment_dataset.yaml`

I discussed this with Claude and generated `rag_pipeline/judge_alignment/build_dataset.py`.

#### Manually labelling faithfulness

I've now labelled all 8 samples taken from the ground truth dataset (i.e the ones that are answerable and not refused). Here are the number of samples for each level:

- `fully_supported`: 7 samples
- `minor_unsupported`: 0 samples
- `major_unsupported`: 1 sample

One idea for generating more samples is that, for a given question, I can adjust the answer to give a different rating. For each question, we can repeat this so that we have one answer from each category. In evaluation we can then check that the judge ranks the fully supported answer highest and the major unsupported answer the lowest. The `perturbation` field in the ground truth samples was designed to record the choice of adjustment.

However, answers for the same question are not independent samples, so we should only use the original answer when calculating confidence intervals.

I asked Claude to generate an interactive streamlit app to make labelling easier and more visual. I used this to label adjusted (perturbed) versions of the 8 existing samples. See `rag_pipeline/judge_alignment/label_app.py`. Now, I have 8 samples for each of the 3 categories.

### 3. Write a module to score the dataset with a specific judge

Currently, `run_evaluation.py` scores a pipeline run with the judge set in `config.py`. I need the judge to score my fixed, labelled dataset, and I need to record its reasoning so that I can investigate disagreements between my scores and the judge's. Therefore I'll add a new module `rag_pipeline/judge_alignment/run.py` to do this.

Running this new module produced the results file `results/judge_alignment/qwen3-8b_citations.json`. For each sample in `judge_alignment_dataset.yaml`, this records:

- `status`: indicates whether the judge produced a score, or if there was an error
- `judge_faithfulness_score`: a score between 0-1. This is the fraction of statements that were deemed to be supported by the contexts.
- `statements`: the statements that the judge breaks the answer down into. The judge scores each statement with a 1 or a 0 before calculating the overall faithfulness score.
- `verdicts`: a list of dictionaries, each containing a statement, its 'verdict', which is a 1 or 0 (1 indicates that the statement is supported), and the reason for that verdict.


### 4. Measure alignment between the human and LLM judge scores

#### Metrics

With 8 samples per rating, one sample moves a rate by 12.5 points, so I'll report counts (e.g. 7/8) as well as percentages.

1. **Recall (flagged):** the share of unsupported answers the judge flags, i.e. scores below 1 (TP / (TP + FN)). I'll report it for minor and major separately as well as combined, because missing a major claim matters much more than missing a minor one. The judge doesn't need to tell the two apart for this.
2. **Recall (right statement):** the share of unsupported answers where the judge marked the actual unsupported text 0, not just some other statement. Each minor and major sample records its unsupported text in `unsupported_claims`, copied word for word from the answer. `rag_pipeline/judge_alignment/claim_matching.py` finds the judge statement most similar to each claim (BGE embedding similarity) and checks its verdict. A sample counts only if every one of its claims was matched to a 0. This can't be higher than recall (flagged); the gap between them is the number of answers flagged for the wrong reason. The matcher marks weak or near-tied matches for checking by hand, and on the first run I'll check every match by hand before relying on it for other judges. Reported for minor, major and combined, like recall (flagged).
3. **False positive rate:** the share of fully supported answers that the judge flags as unsupported (FP / (FP + TN)). If only answers scoring 1 were shown to users, these are good answers that would be withheld.

I won't report precision, the share of flagged answers that really were unsupported (TP / (TP + FP)). Precision depends on how common unsupported answers are in the data, and in this dataset they're artificially common: I built two unsupported answers for every supported one, whereas in real use most answers should be supported. Recall only looks at unsupported answers and the false positive rate only looks at supported ones, so neither depends on the balance between them, and together they describe the judge fully.

`rag_pipeline/judgel_alignment/measure_alignment.py` calculates these metrics.

#### Disagreement list

The disagreement list will record every missed unsupported answer, every false positive, and every sample flagged for the wrong statement, each shown with the judge's statements, verdicts and reasons. This will help me understand the mistakes made by the judge.

#### Limitations

- The judge's verdicts are only 1 or 0, so they can't distinguish "not mentioned" from "contradicts the leaflet", even though my rubric treats a contradiction as major.
- A rule of only showing answers that score 1 would be stricter on longer answers, since each extra statement is another chance of a spurious 0.
- This judge takes 20–90 seconds per answer on my laptop, so it can be used for evaluation but not for checking answers live.
- Getting the judge itself to tell minor from major would need a custom judge prompt built around my rubric. That's a possible idea for step 6.

### 5. Compare judges

Once I've run `rag_pipeline/judge_alignment/run.py` with one LLM judge and measured alignment, I'll repeat with a different LLM.

Here are some ideas from Claude, which I'll revisit when I reach this stage:

- The current judge wasn't chosen for quality. You picked qwen3:8b because gpt-oss:20b ran out of memory (ADR 001). It's likely the weaker judge, and running it with reasoning off may make it less careful.

- Comparing is cheap once tasks 1–5 are done. Your ratings are reused for every judge, as ADR 003 intended, so each extra judge only costs a scoring run.

- Some disagreement may be noise. Rerunning a judge shows how much of its disagreement is randomness rather than judgement.

- The choice affects every future faithfulness score, so it belongs in an ADR.

- Run task 3 for each candidate judge, then task 5 against the same ratings. Candidates:

    - qwen3:8b with reasoning off (current)
    - qwen3:8b with reasoning on
    - gpt-oss:20b with 1 worker and a smaller context, if it fits in memory (ADR 001)
    - optionally, a hosted model as a best-case reference

- None should be from the Llama family.

- Compare: recall (minor and major separately), false positive rate, samples flagged for the wrong statement, NaN or failed scores, and run time.

- Rerunning the chosen judge once on the same dataset shows how stable its scores are.

- Record the choice as ADR 009.

### 6. Take a closer look at the best judge

Look at where the judge disagrees with my ratings, and try to understand why.

## Results

Running `rag_pipeline/judgel_alignment/measure_alignment.py` calculates the alignment metrics between the judge ratings and my ratings on `judge_alignment_dataset.yaml`. It writes the following files to `results/judge_alignment`:

- `qwen3-8b_citations_metrics.csv`: one row per metric. Includes overall count and rate per metric, as well as bootstrapped 95% confidence intervals
- `qwen3-8b_citations_samples.csv`: contains one row per sample, with columns including the human rating, judge faithfulness score, whether the answer was unsupported and caught / missed / false positive etc
- `qwen3-8b_citations_disagreements.md`: for this run, the disagreements list is empty

It also produces the chart below which shows the judge's score for each sample, grouped by my rating (one dot per sample). It shows at a glance where the judge's scores sit for each level.

![Faithfulness judge alignment with human labels](../results/visualisations/baseline/faithfulness_judge_alignment.png)

