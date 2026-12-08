# Faithfulness rubric

How I rate answers in the judge alignment dataset. The reasons for this rubric, and how the ratings are compared with the judge's scores, are in `llm_judge_alignment.md`.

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
