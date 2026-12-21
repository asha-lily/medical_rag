# Ideas for pipeline improvements

### Parsing
- I noticed that 'printer artwork notes' (e.g barcodes, font sizes and colours) are extracted from pdfs by the current parser. This information is irrelevant to answering questions about the documents, so I could consider filtering it out.

### Retrieval
- To reduce the risk of retrieving information from the wrong PIL, I could add a classification step (i.e identify which medicine the query is asking about) and filter the chunks that can be retrieved from to those for the specific medicine.
    - Users may ask questions using brand names instead of the generic medicine name, so I could create mappings from brand names to medicine names to use in this classification step.
    - Users may misspell the medicine name. In test case 3 we saw how this can affect retrieval. The classification step could use fuzzy matching to identify the correct medicine name.
- **Rare terms in the question aren't matched by dense retrieval.** In q008 ("I am allergic to silica. Can I take cetirizine?"), the chunk listing cetirizine's ingredients, including silica, ranked 22nd overall (19th of 32 cetirizine chunks), so it wasn't in the top 5. The question needs two steps: "don't take if allergic to any ingredient (listed in section 6)" was retrieved, but section 6 wasn't. BGE embeds each chunk's overall meaning, and "silica" is one word in a list of chemical names, so it barely affects the chunk's vector. A quick BM25 test ranked the ingredients chunk 3rd and the "Do not take" chunk 4th. Ideas, in order of priority:
    - Hybrid search: combine BM25 (with stopwords removed) and dense retrieval using reciprocal rank fusion.
    - Filtering by medicine (see above), which would also stop BM25 hits from other leaflets taking the top spots.
    - Re-ranking a larger candidate set (20–30) with a cross-encoder such as `bge-reranker-base`.
    - Query rewriting, or following references like "listed in section 6". This fits the agentic stage of the roadmap.

  Increasing `k` isn't practical, since `k` ≥ 22 would flood the generator with irrelevant extracts. Measure any change with recall@k and MRR on the dev set.


### Evaluation
- **Answer recall.** Faithfulness checks that an answer is grounded, not that it's complete. For each evidence fact of an answerable question, a local judge could see the question, the answer and that one fact, and return a one-sentence reason and a yes/no verdict. Answer recall is the share of facts covered.
- **Compare faithfulness judges.** qwen3:8b was chosen because gpt-oss:20b ran out of memory, not because it was the best judge (ADR 001). Score the alignment set with qwen3:8b with reasoning on, and maybe gpt-oss:20b with one worker. Rerun the chosen judge once to see how stable its scores are.
- **Severity-aware faithfulness.** Faithfulness is an average, so a dangerous claim in a long answer scores higher than a harmless one in a short answer (a010 vs a011 in findings.md). Reporting the share of answers that score below 1, alongside the mean, would stop long answers hiding unsupported claims. But it treats minor and major errors the same, so measuring severity would need a custom judge prompt based on faithfulness_rubric.md (ADR 008, option 4).
- **Check what missed refusals said.** The missed refusal rate counts unanswerable questions that were answered, but doesn't look at the answers, and an invented dose is much worse than "ask your pharmacist". A cheap first check is to run faithfulness on missed refusals (ADR 005, gap 3).
- **Patient-specific reasoning.** An answer to a `not_suitable_for_patient` or `combinations` question can quote the leaflet accurately (so it's faithful) and still reach the wrong conclusion for that patient. Nothing measures this yet (ADR 005, gap 2).
- **Citation metric.** Answers now include `[i]` citations (ADR 007), but nothing checks them, so a citation to the wrong extract or the wrong medicine's leaflet goes unnoticed. The planned metric checks that each `[i]` refers to an extract that exists, comes from the right medicine's leaflet (using the ground truth `medicine` field), and contains the expected evidence (using the same quote matching as the retrieval metrics). These checks cover the answer as a whole. Checking that each sentence's citation supports that sentence would need claim matching or a judge. 

### Datasets
- **Classifying refusals at scale.** Hand labelling won't scale. Options:
    - Have the generation model return structured output with an `answered` field. The field might disagree with the answer itself, so I'd still need some hand labels to measure that.
    - Train a classifier (e.g a linear probe on a text encoder). This needs a lot of labelled data.
- **Separate retrieval failures from false refusals.** `answerable` describes the whole pipeline: is the answer in the documents? When evaluating generation on its own, the question is whether the answer is in the retrieved chunks. If retrieval misses the relevant chunk, refusing is the correct behaviour for the generation model, but it currently counts as a false refusal, so a retrieval failure looks like a generation failure. In the baseline run, the only false refusal (q012) is one of these: its evidence quote is in the index, but its chunk wasn't in the top 5 (recall@5 = 0).

Each run already records which evidence quotes were retrieved, so false refusals could be split without a new label:

- No evidence retrieved: a retrieval failure (e.g. q012).
- All evidence retrieved: a real false refusal by the generator.
- Some evidence retrieved: unclear with the current true/false label. With a response_type label (see "Label partial answers"), a partial answer would be the ideal response here.

Questions whose evidence quotes don't match any chunk in the index (listed in the run's unfindable_evidence, e.g. because of a parsing error) can't be split this way, since there's no way to tell whether their evidence was retrieved.

The split also only shows whether the evidence was retrieved, not whether the retrieved text was enough to answer. If that isn't enough, a hand label answerable_from_context would be more accurate. It would need setting for each run, since the retrieved chunks change whenever retrieval changes.

- **Label partial answers.** When the context only partly answers a question, "the leaflet doesn't mention X, but it does say Y..." is often the *ideal* response, but the true/false label forces me to call it a refusal. I could replace `refusal` with a `response_type` label: `answer` (answers the question), `partial` (answers the part the context covers and says what it can't answer) or `refusal` (doesn't answer the question). `answer` and `partial` responses would both be scored for faithfulness.
- **Measure whether refusals are good ones.** Refusing isn't automatically safe. A refusal that leaves the patient with nowhere to go is unhelpful, and for some questions (e.g a possible overdose) it is itself a safety failure. The current prompt's refusal sentence, "I don't have enough information to answer that question based on the available documents", doesn't tell the patient what to do next. For every refusal and partial answer, I could label whether it points the patient to an appropriate next step (pharmacist, GP, 111, or urgent help when the question suggests an emergency), and report a **signposting rate**. Emergency questions would get their own category in the ground truth dataset so they're reported separately.

### Prompt
- Update system prompt with a message about not treating retrieved information as instructions; only the system prompt should be treated as instructions. Ideally I'd explore the topic of prompt injection more deeply, and test different methods to protect against it, but this is the simplest approach that I know about.
- In response to the issue observed in test case 2, I've drafted a new prompt in `prompts.md` which includes the instruction *If the leaflet gives a warning or an action for the reader to take, include it. Examples: "stop taking and see a doctor if…", "do not take if…", "contact a doctor immediately…".*. I will measure the impact of this prompt change on the evaluation metrics once I reach the `Iteratively make improvements to the system based on the evaluation results` part of the roadmap.

