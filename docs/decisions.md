# Decision log


### ADR 001: Use qwen3:8b instead of gpt-oss:20b as the RAGAS judge

**Date:** 2026-10-09  
**Status:** Accepted

**Context**
RAGAS needs an LLM judge to score faithfulness and answer relevancy. The judge runs locally through Ollama on a 16GB Apple M2, and it has to come from outside the Llama family because the generator is `llama3.2`. My first choice, `gpt-oss:20b`, crashed during the baseline run with a Metal out-of-memory error (`kIOGPUCommandBufferCallbackErrorOutOfMemory`). Activity Monitor showed memory almost full.

**Options considered**
1. Keep `gpt-oss:20b` and cut memory use (smaller context window, one worker, a quantised KV cache, closing other apps). This keeps the stronger judge, but its weights alone take up most of the 16GB.
2. Switch to `qwen3:8b`. It's less than half the size and from a different family, but it's a weaker judge.
3. Use a hosted judge such as Claude Haiku via `langchain-anthropic`. This removes the memory limit, but I rejected it mainly because of cost. A second reason: a local judge mirrors what I'd want in production, where I wouldn't send sensitive medical data to a third-party API.

**Evidence**

| Judge | Size (`ollama list`) | Settings | Baseline run (5 answered questions) |
|---|---|---|---|
| `gpt-oss:20b` | 13 GB | context 20000, 2 workers, reasoning "low" | Crashed at ~315 s/it, 0 scores |
| `qwen3:8b` | 5.2 GB | context 9000, 1 worker, reasoning off | 5/5 scored, no NaNs |

I didn't try option 1. The model was already close to the memory limit when it loaded, so a smaller model seemed more reliable than tuning settings.

**Decision**
I will use `qwen3:8b` as the RAGAS judge, with reasoning off, a 9000-token context window and one worker.

**Consequences**
- Positive: evaluation runs to completion on my laptop, and the judge is still independent of the generator.
- Negative: the judge is likely weaker on subtle faithfulness calls, and turning reasoning off may make it less careful. The baseline RAGAS scores come from a judge I haven't checked against human labels. A smaller context window raises the risk that inputs get silently cut off, which would lower faithfulness. With one worker, runs are slower.
- Revisit if: `qwen3:8b` agrees poorly with my hand labels, NaN scores start to appear, or a hosted judge or more memory becomes an option.


### ADR 002: Flag answers judged non-committal by their exact-0 answer relevancy

**Date:** 2026-12-02  
**Status:** Superseded by ADR 004

**Context**
In RAGAS 0.4.3, AnswerRelevancy asks the judge to generate a question from the answer and to say whether the answer is non-committal ("evasive, vague, or ambiguous"). It does this `strictness` times (default 3). The score is the mean cosine similarity between the generated questions and the real question, multiplied by 0 if every generation calls the answer non-committal. I already leave refusals out of RAGAS, but the judge makes its own non-committal call, so an answer I've labelled as answered can still score 0 if it hedges. This happened in the baseline: Q013 got a faithful answer that noted what the leaflet doesn't say, and it scored 0. That 0 isn't a NaN, so nothing warned me, and it quietly pulled down the mean.

**Options considered**
1. Make it visible. Treat an exact-0 answer relevancy as "judged non-committal", save it as a column, and report the mean with and without these answers plus how many there were. This is cheap, but it infers the flag rather than reading it.
2. Record the flag directly. Subclass `AnswerRelevancy` and override `_calculate_score` to save each generation's non-committal vote, the generated questions and the cosine before the multiplier. This shows split votes (e.g. 2 of 3) and what the score would have been. But it depends on a private method, gets its data out through a side channel keyed by question text, and needs more code and tests.

**Evidence**

Baseline answer relevancy for the 5 answerable, answered questions: 0.911, 0.968, 0.933, 0.826 and 0.0 (Q013, with faithfulness 1.0).

| | Mean answer relevancy | n |
|---|---|---|
| All answered questions | 0.73 | 5 |
| Excluding judged non-committal | 0.91 | 4 |

Without the non-committal multiplier, the score is a mean cosine similarity. With BGE-small embeddings that is practically never exactly 0, because even unrelated sentences usually score around 0.3–0.6. Failed judge calls give NaN, not 0. So an exact 0 can be read as "judged non-committal". I haven't measured this; it rests on how the metric and the embeddings behave.

**Decision**
I will use option 1. `score_ragas` adds a `judged_noncommittal` column (`answer_relevancy == 0`), and the report prints answer relevancy excluding these answers, the count, and their ids. The headline mean is unchanged.

**Consequences**
- Positive: a non-committal 0 can no longer hide in the mean, earlier runs stay comparable, and the change is small and easy to test.
- Negative: the flag is inferred, not read from the judge. I can't see split votes, where the judge thought an answer was evasive on some generations but it still got a normal score. I also don't know what a flagged answer would have scored. Hedged answers are still scored 0; this only makes them visible.
- Revisit if: I upgrade RAGAS (check the scoring formula hasn't changed), I change the embedding model, answers judged non-committal become common (consider option 3), or I start checking the judge's non-committal calls against my own labels as part of judge alignment (consider option 2).


### ADR 003: Measure faithfulness alignment with per-answer human ratings

**Date:** 2026-12-03  
**Status:** Accepted; the way ratings are compared with scores is replaced by ADR 008

**Context**
I want to know whether the RAGAS judge's faithfulness scores can be trusted, so I need human labels to compare them against. In RAGAS 0.4.3, the judge splits each answer into statements, marks each one 1 if it can be inferred from the retrieved contexts and 0 if not, and reports the fraction marked 1. I need to decide what to label and how to compare it with the score.

**Options considered**
1. Give each answer my own 0–1 faithfulness score. This compares directly with the judge, but I have no principled way to pick a number like 0.83.
2. Label each statement the judge extracts as supported or not, and measure agreement with its verdicts (% agreement, Cohen's kappa). This mirrors how RAGAS works and shows exactly where the judge goes wrong. But it can't catch a claim the judge never extracted, and each judge splits answers differently, so I'd have to relabel for every judge I compare.
3. Rate each whole answer as **fully supported**, **minor unsupported detail** (harmless, and wouldn't change what the patient does) or **major unsupported or contradictory claim** (contradicts the contexts, or is an unsupported claim about dose, duration, interactions, who can take it, side effects or when to get help). This catches claims the judge missed, reflects severity, and is labelled once and reused for every judge. But it doesn't test individual verdicts, and comparing a 3-level rating with a 0–1 score needs ranking and threshold methods rather than exact agreement.
4. Do both 2 and 3. This is the most informative option, but also the most labelling.

**Evidence**
None yet. The baseline has only 5 answered questions with RAGAS scores, which is too few to compare options with data. This decision is about method.

**Decision**
I will use option 3. If I find that one judge is much better than the others overall, then I could manually label each statement (i.e option 2) to evaluate alignment more deeply, at least for the samples where I disagree with the judge.

I'll compare ratings with the judge's score in two ways:
1. Plot the judge's scores grouped by my rating, and read the judge's reasoning for outliers (e.g. a "major" answer scored 1.0).
2. Spearman correlation between my rating (fully = 3, minor = 2, major = 1) and the score: does the judge rank answers the way I do?

**Consequences**
- Positive: ratings are reusable across judges, and labelling one answer is quicker than labelling all its statements.
- Negative: the results only show how well the judge matches my judgement, and I'm not a medical expert. The line between minor and major is a judgement call. The ratings don't show whether low agreement comes from how the judge splits answers or from its verdicts, except where I label statements. Each level needs at least 10–15 answers, so I'll need deliberately damaged answers for the "major" level, and these may be easier to catch than real failures.
- Revisit if: many disagreements turn out to come from how the judge splits answers (consider labelling statements for every answer), a domain expert becomes available to label, or I change the faithfulness metric or upgrade RAGAS.


### ADR 004: Drop the answer relevancy metric

**Date:** 2026-12-03  
**Status:** Accepted

**Context**
To ensure the system is as safe as possible, the most important features of the generated answers are:
- they should be grounded in the leaflet
- when the leaflet doesn't answer the question, they should say so (i.e refusal)
- they should include all the important information, especially safety information
RAGAS answer relevancy (see ADR 002 for how it's calculated) turned out to be a poor fit while I was planning how to check it against human labels:
- Its non-committal check sees only the answer, not the question. An honest "the leaflet doesn't say when you can drive again" can look evasive and score 0, as Q013 did in initial testing. This penalises the behaviour the project is trying to encourage.
- It doesn't measure completeness. An answer that lists 1 of 5 serious side effects can be on-topic and score well. For PILs, missing information is a bigger risk than an off-topic answer, and none of my current metrics measure it.
- Apart from the non-committal 0s, its scores bunch together (0.83–0.97 in the baseline), so it barely separates good answers from mediocre ones.

**Options considered**
1. Keep answer relevancy and check it against human labels (a non-committal label and a 3-level relevance rating). This keeps an established metric, but it's a lot of labelling for a metric that doesn't measure what I care about most.
2. Drop it and add answer recall of evidence facts. Each answerable question in the ground truth set already lists its evidence: the facts a complete answer needs. For each fact, a local LLM judge could decide whether the answer states it, and answer recall is the fraction of facts covered. Yes/no verdicts per fact are also easy to check by hand. I would need to configure this local LLM judge myself and write a prompt; for faithfulness this is all handled by RAGAS.
3. Use a RAGAS reference-based metric that compares the answer with `reference_answer`, such as factual correctness. This is off the shelf, but it splits both texts into claims, which is harder to check by hand, and it doesn't use the evidence items.

**Evidence**
Baseline answer relevancy for the 5 answerable, answered questions: 0.911, 0.968, 0.933, 0.826 and 0.0. Q013 scored 0 as judged non-committal, with faithfulness 1.0, although I'd say it answered the question.

**Decision**
I will use option 2, in two steps.
- Now: remove AnswerRelevancy from the RAGAS evaluation, along with the `judged_noncommittal` column and the report lines that ADR 002 added. RAGAS now scores faithfulness only.
- Later, after checking faithfulness against my labels (ADR 003): add answer recall, using the same local judge as RAGAS. The judge would see the question, the answer and one evidence fact per call, and return a one-sentence reason and a yes/no verdict. It would score answerable questions the model answered, as faithfulness does, and leave out questions whose evidence quotes can't be found in the index, as the retrieval metrics do.

**Consequences**
- Positive: honest hedging is no longer penalised, evaluation no longer needs embeddings, and I can focus on faithfulness alignment first. Once added, answer recall will measure completeness, and checking its judge comes down to one yes/no per fact.
- Negative: answer relevancy from earlier runs can't be compared with new runs. Until answer recall is added, nothing measures completeness. Nothing measures padding or off-topic content either, so a padded answer like Q013's wouldn't be caught. Answer recall will depend on the evidence lists: a fact missing from a list is never checked, and a listed fact the question doesn't really need lowers recall unfairly. One judge call per fact will make evaluation slower, and the judge prompt will need its own check against my labels before I trust it.
- Revisit if: the answer recall judge's verdicts often disagree with mine, padded or off-topic answers become a problem (consider a conciseness check), or the evidence lists turn out to be incomplete.


### ADR 005: Acknowledgement of gaps in the metrics

**Date:** 2026-12-03  
**Status:** Accepted

**Context**
I've reviewed which cases my current metrics cover:

| Case | Measured by |
|---|---|
| Answerable: was the evidence retrieved? | recall@k, MRR |
| Answerable: did the model refuse wrongly? | false refusal rate |
| Answerable and answered: is it grounded in the retrieved chunks? | faithfulness |
| Answerable and answered: is it complete? | nothing yet (answer recall, planned in ADR 004) |
| Unanswerable: did the model refuse? | refusal rate, missed refusal rate |

Apart from completeness, the following cases aren't measured:
1. **Partly answerable questions.** The leaflet answers part of the question but not all of it. For example, Q013's leaflet says not to drive if drowsy, but not when you can drive again. A good answer gives what the leaflet says and makes clear what it doesn't. My refusal label is yes/no, so these answers just count as "answered". Faithfulness catches it if the model fills the gap with made-up information, but nothing checks that the answer flags the gap.
2. **Applying the leaflet to the patient's situation.** Questions in the `not_suitable_for_patient` and `combinations` categories need the model to reason about a specific patient. An answer can quote the leaflet accurately (so it's faithful) and still reach the wrong conclusion for that patient.
3. **What a missed refusal said.** The missed refusal rate counts unanswerable questions that were answered, but doesn't look at the answers. An invented dose is much worse than "ask your pharmacist".
4. **Citations.** The generation prompt doesn't currently ask the model to cite its sources (see ADR 007). Once it does, nothing checks that the citations point to the right chunks.

**Options considered**
1. Add metrics or labels for all four gaps now. This gives fuller coverage, but it means several new labels or judges before I've checked that my existing judge (faithfulness) can be trusted.
2. Record the gaps and prioritise: check faithfulness alignment first (ADR 003), then add answer recall (ADR 004), and come back to these gaps afterwards.

**Evidence**
From the baseline run (13 questions): there were no missed refusals, so gap 3 hasn't come up yet. Q013 is a partly answerable question (gap 1). I haven't looked at citations or at how the model reasons about specific patients.

**Decision**
I will use option 2, to keep the evaluation simple and focus on the most important metrics first. These gaps should be listed as known limitations when I report results.

**Consequences**
- Positive: less to build, label and check at once, and the work stays focused on whether the existing metrics can be trusted.
- Negative: an answer can score well on every current metric and still fail to flag what the leaflet doesn't say, reach the wrong conclusion for a patient, or cite the wrong source. Missed refusals are counted but their content isn't checked.
- Revisit if: missed refusals start appearing (run faithfulness on them as a cheap first check), partly answerable questions turn out to be common (consider a `partial` refusal label), I add more patient-specific questions, or citations are going to be shown to users.


### ADR 006: Separate datasets for developing, testing and judge alignment

**Date:** 2026-12-03  
**Status:** Accepted; bootstrap intervals now apply to recall and false positive rate instead of Spearman (ADR 008)

**Context**
Now that I'm working on LLM judge evaluation, my project needs 3 kinds of data. To avoid confusion between these datasets, I've decided to lay them out clearly:

1. A `dev` set: samples to iterate on the pipeline with, e.g. tuning the generation prompt
2. A `test` set: samples to report the pipeline's performance on, without having tuned on them
3. An `LLM judge alignment` set: samples for checking the LLM judge against my own ratings (ADR 003), and later the answer recall judge (ADR 004)

I need to decide how these relate, how big they should be, and when the test set is used. `docs/evaluation.md` already plans a "dev"/"test" split of the ground truth set.

**Options considered**
1. Dev and test splits of the ground truth set, plus a separate judge alignment set built only from dev questions, using the test set only at milestones. This keeps reported numbers honest, at the cost of writing more questions.
2. As option 2, but with judge alignment samples drawn from test questions too. This gives more variety, but rating answers means reading them closely, which would tempt me to tune the pipeline on test questions.

**Evidence**
Rough 95% confidence intervals show what each size can detect:

| Questions | 95% interval for a rate of about 80% |
|---|---|
| 25 | ±16 points |
| 50 | ±11 points |
| 100 | ±8 points |

| Alignment samples | 95% interval for a Spearman correlation of 0.7 |
|---|---|
| 30 | 0.45–0.85 |
| 60 | 0.54–0.81 |
| 100 | 0.58–0.79 |

**Decision**
I will use option 2. The numbers of samples I've specified are low because for the first iteration of this project I don't want to spend so long labelling that I don't have time to cover the main areas (see project roadmap). As I've acknowledged in `evaluation.md`, for a production system I'd want to be more rigorous about the size and diversity of the test datasets.
- **Dev set**: the pipeline is tuned on it. My current 13 questions are dev, because I've already studied them.
- **Test set:** ideally this should be written alongside the dev questions, then split from them randomly, stratified by category. I've already written a small dev set, so when I add more samples I'll split and add some to the test set. I'll run it only at milestones: freeze the pipeline, run once, and report. If I change the pipeline because of something the test results showed, those questions become dev questions and I'll need new test questions. Targets: 20 dev and 20 test questions, with a few per category in each.
- **Judge alignment set:** frozen samples (question, contexts, answer) from dev questions only, plus deliberately damaged copies, to check whether the judge evaluates them appropriately. I'll start with about 30 samples, roughly 10 per rating level. I'll compute 95% bootstrap intervals (1,000 resamples) for Spearman, and for the difference between judges. With this small sample size, the difference between the leading judges may be too wide to choose between them, in which case I'll consider adding more samples and recomputing.
- **Answer recall later** reuses the same alignment samples with a new set of labels, plus damaged copies that remove facts. Since I'll need to tune the judge prompt, I need both a dev set and a test set, so I'll hold back about a third of the dev set to use as a test set.

**Consequences**
- Positive: reported test numbers aren't inflated by tuning. The judge alignment work can't leak into the test set. The bootstrap rule tells me when I have enough alignment samples, and the same samples serve both judges.
- Negative: more questions to write. Sets this small can only detect large differences, roughly 15–20 points for rates or about 0.15 in Spearman, so small improvements won't be measurable. Choosing a judge on the alignment set is a mild form of tuning on it. Every time I tune on test results, I need fresh test questions.
- Revisit if: I need to detect smaller differences (more questions), the test set gets used for tuning (replace it), or the alignment intervals stay too wide after adding samples.

### ADR 007: Include citations in the generation prompt, and remove them before RAGAS

**Date:** 2026-12-07
**Status:** Accepted

**Context**
Citations matter for this project: `project_intro.md` says the system should return them with every answer, so a reader can check the answer against the leaflet. Citations add complexity to evaluation:
- RAGAS faithfulness splits the answer into statements and checks each one against the retrieved contexts. The generator sees each chunk under a `[i] Source: <file>, page <n>` header, but the judge only gets `page_content`, without the file name or page. A citation such as "according to paracetamol_PIL.pdf, page 3" can become a statement the judge can't verify, so it counts as unsupported and lowers faithfulness even when it's correct.
- Nothing checks whether a citation points to the right extract, so citations would go unevaluated.

Leaving citations out until later would also make results harder to compare: adding them back changes the prompt, which may change refusal rates and faithfulness as well, so every run before that point would need re-running to compare like with like. The sooner the prompt includes citations, the fewer runs are affected.

**Options considered**
1. Keep the citation instruction and score answers with citations included. This is simple, but faithfulness would penalise correct citations, and the citations themselves would be unchecked.
2. Keep the citation instruction, remove citations from answers before RAGAS faithfulness, and add a citation metric. This is the right long-term setup, but it's the most to build.
3. Remove the citation instruction for the MVP, and do option 2 later.
4. Do option 2 now, but leave the citation metric until later.

**Evidence**
In early end-to-end tests with the citation instruction, the model cited the correct source and page (`findings.md`, test case 2). The judge alignment ratings don't need redoing under any option: the alignment samples store answers exactly as the judge receives them, which is without citations if citations are removed before RAGAS.

**Decision**
I will use option 4.
- **Prompt:** the model writes only inline markers that refer to the numbered extracts, e.g. `[2]` or `[1][3]`, and is told not to write a sources list or cite the refusal sentence. The prompt includes a short example, since small models follow examples more reliably than descriptions.
- **Sources list:** built in code (`format_sources` in `generation.py`) from the metadata of the cited extracts, as `[i] <Medicine> leaflet, page <n>, section "<heading>"`. The model can only get the number wrong, not the file name or page. The page is where the section starts, since Docling records one page per section.
- **RAGAS:** `strip_citations` removes the `[i]` markers before faithfulness is scored. The run file keeps the full answer. New judge alignment samples also store the stripped answer.
- **Run files:** the system prompt and human template now live in `GenerationConfig`, so every run file records the exact prompt that produced its answers.
- **API:** `/query` returns only the cited sources, each with the `index` of its `[i]` marker.

Later, I will add a citation metric that checks each `[i]` against the extracts: that it refers to an extract that exists, comes from the right medicine's leaflet, and contains the expected evidence.

**Consequences**
- Positive: answers cite their sources, which enables the user to verify them. Faithfulness scores aren't affected by citations the judge can't verify. Source lists can't contain miscopied file names or pages. Later runs are comparable with each other, because the prompt already includes citations.
- Negative: the existing baseline used the prompt without citations, so it isn't directly comparable with later runs, and I need a new baseline run. Citations go unchecked until the citation metric exists, so a citation to the wrong extract or the wrong medicine's leaflet won't show up in any metric. Removing citations before RAGAS depends on the model using the `[i]` format; any other format it uses will still be scored as an unsupported statement.
- Revisit if: the new run shows the model drifting from the `[i]` format (update `strip_citations`), answers are going to be shown to users (build the citation metric first), or I move to the revised prompt in `prompts.md`.

### ADR 008: Measure judge alignment as detecting unsupported answers, and check the judge flagged the right statement

**Date:** 2026-12-09  
**Status:** Accepted

**Context**
ADR 003 compares my per-answer ratings (fully supported, minor unsupported, major unsupported) with the judge's faithfulness score using a plot and Spearman correlation. The first judge run on the alignment set (qwen3:8b, reasoning off, `results/judge_alignment/qwen3-8b_citations.json`) showed two problems with that:
- The score is the fraction of statements the judge marks supported, so it reflects how much of an answer is unsupported, not how serious the unsupported part is. a010 (major: tells the patient they can keep taking the tablets) scored 14/15 = 0.93. The judge did mark the dangerous statement 0, but the 14 supported statements diluted it.
- The judge's output can't distinguish minor from major: each verdict is only 1 or 0. So there's no judge output that corresponds directly to my middle level.

A score below 1 is also only evidence that the judge marked *some* statement unsupported, not the one that actually is.

**Options considered**
1. Keep ADR 003's method: Spearman between my 3 levels and the score, plus score bands. Simple, but it assumes the score reflects severity, which a010 shows it doesn't. Many scores are also tied at 1.0.
2. Binary classification: unsupported (minor or major) as the positive class, flagged if the score is below 1. Matches what the judge can actually tell me, and maps onto a production rule of only showing answers that score 1. But it can count a sample as caught when the 0 verdict is on the wrong statement.
3. Option 2, plus checking that the flagged statement is the unsupported one, by recording the unsupported text in each sample and matching it to the judge's statements.
4. Replace RAGAS faithfulness with a custom judge prompt that rates severity using my rubric. This would allow a direct 3-level comparison, but it's a new metric to build and validate, and it moves away from the RAGAS faithfulness the pipeline currently uses.

**Evidence**
From the first run (`results/judge_alignment/qwen3-8b_citations.json`, 24 samples, all scored, none failed), counting a score below 1 as flagged: fully supported 1/8 flagged (a007), minor 7/8 (a009 missed), major 8/8. These counts don't yet check which statement was flagged. On a010, matching the unsupported sentence to the judge's statements with BGE embeddings picked the right statement with similarity 0.91, against 0.64 for the next best, so matching by best similarity looks workable.

**Decision**
I will use option 3. At a later point I could implement a custom judge to rate severity (as suggested in option 4), and compare its performance to that from option 3.
- **Classes:** positive = unsupported (minor or major), negative = fully supported. Flagged = score below 1.
- **Metrics:** recall, reported for minor and major separately as well as combined, and false positive rate on fully supported answers. Reported as counts as well as percentages. Not precision: it depends on how common unsupported answers are, and this dataset has twice as many unsupported answers as supported ones by design, so its precision would overstate how the judge performs in real use, where most answers should be supported.
- **Right statement:** a new `unsupported_claims` field on each minor and major sample holds the unsupported text, copied word for word from the answer. The loader checks each claim appears in the answer (after `normalise()`), that fully supported samples have none, and, with `require_claims=True`, that every minor and major sample has some. `claim_matching.py` matches each claim to the most similar judge statement and checks its verdict; a sample only counts as caught if that statement was marked 0. Weak matches (similarity below 0.8) and near-ties with the runner-up (within 0.05) are marked for checking by hand. Both thresholds are starting values, to calibrate by checking every match by hand on the first run.
- **Dropped:** Spearman and the score bands. The plot of scores by rating stays as a picture only. Bootstrap intervals (ADR 006) apply to recall and false alarm rate instead of Spearman.

**Consequences**
- Positive: the metrics match what the judge can actually tell me. Recall for major answers shows directly whether dangerous claims get through. Checking the flagged statement separates real catches from lucky ones. The claims are labelled once and reused for every judge, like the ratings.
- Negative: the judge's severity isn't measured at all; minor and major only differ in how I report recall. Filling in `unsupported_claims` is extra labelling. The matcher is itself a model that can be wrong, so it needs checking by hand.
- Revisit if: the matcher often disagrees with my manual check (change the similarity measure or thresholds), I need the judge to tell minor from major (option 4), or I change the faithfulness metric or upgrade RAGAS.
