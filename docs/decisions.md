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
**Status:** Accepted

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
