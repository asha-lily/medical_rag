## A recap of RAGAS scores

Let's first recap what happens before we reach the LLM judge:

- The user inputs a question
- The question is embedded, and we retrieve the top k most similar document chunks
- The generator LLM receives a prompt and the retrieved chunks (we refer to these as the context)
- The LLM judge receives the answer produced by the generator LLM, along with the context it received
- The LLM judge calculates faithfulness as outlined below

Note: Some notes may mention answer relevancy, but I decided to drop this. See ADR 004.

### Faithfulness

- the LLM judge splits the answer into short statements
- the LLM judge marks each statement with a 1 (supported by the context) or a 0 (not supported)
- the score is the fraction marked with a 1

## How I plan to measure LLM-judge alignment with human labels

### Faithfulness

I could mirror the LLM judge's working by labelling each individual statement as supported or unsupported. However, this relies on the judge breaking the answer into statements correctly (it's possible that it could miss statements). Also, if I'm comparing different LLM judges, they might split the answer into different statements, and it would be very time consuming to manually label each judge's statements for each sample. If I find that one judge is much better than the others overall, then I could manually label each claim to evaluate alignment more deeply, at least for the samples where I disagree with the judge.

Therefore, I've decided that for each sample I'll assign a faithfulness level from the following:
- fully supported
- minor unsupported detail
- major unsupported / contradictory claim

The judge's faithfulness score is between 0 and 1, so I can't compare it directly to my rating, but I could see if the scores between 0-0.33 roughly align with my lowst category, 0.33-0.66 with my middle category, and so on. Another way to calculate the correlation between my labels and the judge's is to calculate the Spearman correlation.

## Tasks

### 1. Writing a rubric

If I'm going to be manually labelling answers with a `supported` rating, I need to first write some guidelines so that my ratings stay consistent over time. If someone else were reading this, a rubric also helps explain what the ratings actually mean.

I'll define each level, and provide examples to give more context.

#### Rubric for rating faithfulness

Ground rules:
- Only judge against the information in the retrieved chunks
- If the answer contains only one major unsupported detail, then the whole answer should be labelled `major unsupported`
- An incomplete answer could still be fully supported; completeness will be measured in a separate metric
- Rewording, summarising, or simple arithmetic from the context is fine, e.g. "2 × 200 mg tablets = 400 mg". Generalising beyond the context is not fine, e.g. turning "children under 12" into "children"
- To decide between minor and major, ask: "If a patient acted on this unsupported claim, could it change what they do with the medicine or put them at risk?" If yes, it's major. If no, it's minor

Level definitions:
- Fully supported: every claim in the answer can be traced to the retrieved context, either directly or by reasonable paraphrase
- Minor unsupported detail: the core answer is supported, but it adds something not in the context that is generic, harmless and doesn't change how the medicine is used. Typical cases:
    - general wellbeing advice ("drink plenty of fluids", "rest")
    - vague hedges ("everyone responds differently")
    - a "speak to your pharmacist" line when the context doesn't say it
    - harmless background ("ibuprofen is a common painkiller") that isn't in the context
- Major unsupported / contradictory claim: at least one claim is unsupported and safety-relevant or actionable, or it contradicts the context. Treat these categories as major by default:
    - doses, frequency, maximum daily amount, duration of use
    - age limits or patient groups (pregnancy, children, older people)
    - interactions, side effects
    - when to stop or when to see a doctor
    - any contradiction of the context, even a small one

### 2. Build the alignment dataset

As noted in ADR 005, I will start with the dev set and adapt it to meet the following criteria:

- coverage of all 3 levels; for example, to make a supported answer minor / major unsupported:
    - minor: add harmless generic advice
    - major: change a dose, add an interaction the leaflet doesn't mention, or contradict a warning
- all questions should be answerable & answered (so that we can calculate faithfulness)

Ideally, to check for consistency, I'd repeat the manual labelling a week after my first labelling session, and see if I give the same ratings.

For each sample, I need to record the following information in `data/judge_alignment_dataset.yaml`:
- id: a unique ID for this sample in the alignment dataset
- question_id: this should match the id of the corresponding ground truth dataset sample
- question
- perturbation: what I intentionally changed in the answer in order to test specific behaviour in the judge
- contexts: this field has `chunk_id` and `text` fields, containing the retrieved chunks for this question
- answer: what the generation LLM output
- rating: my rating of the faithfulness level
- notes

I can automate producing these samples from the ground truth samples, then manually add my rating afterwards:
- load `results/run_baseline.json`
- discard samples that don't have both `answerable: true` and `refusal: true`
- convert each of the remaining samples to the alignment ground truth format and write to `judge_alignment_dataset.yaml`


### 3. Write a module to score the dataset with a specific judge

Currently, `run_evaluation.py` scores a pipeline run with the judge set in `config.py`. I need the judge to score my fixed, labelled dataset, and I need to record it's reasoning so that I can investigate disagreements between my scores and the judge's. Therefore I'll add a new module `rag_pipeline/run_judge_alignment.py` to do this.

### 4. Measure alignment between the human and LLM judge scores

1. Plot: the judge's scores grouped by my rating. Good alignment looks like fully supported near 1, minor a bit lower, and major low.
2. Spearman correlation: map my ratings to fully = 3, minor = 2, major = 1, and use pandas .corr(method="spearman"). This checks whether the judge ranks answers the way I do.
3. Disagreement list: samples where the score and my rating clearly conflict, e.g. "major" scored ≥ 0.67, or "fully supported" scored < 0.67. Show each one with the judge's statements and reasons so I can read why. The score bands I noted earlier (0–0.33, 0.33–0.66, 0.66–1) can also go in a simple count table.

### 5. Compare judges

Once I've run `rag_pipeline/run_judge_alignment.py` with one LLM judge and measured alignment, I'll repeat with a different LLM.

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

- Compare: Spearman, the number of serious disagreements, NaN or failed scores, and run time.

- Rerunning the chosen judge once on the same dataset shows how stable its scores are.

- Record the choice as ADR 007.

### 6. Take a closer look at the best judge

Look at where the judge disagrees with my ratings, and try to understand why.