## A recap of RAGAS scores

Let's first recap what happens before we reach the LLM judge:

- The user inputs a question
- The question is embedded, and we retrieve the top k most similar document chunks
- The generator LLM receives a prompt and the retrieved chunks (we refer to these as the context)
- The LLM judge receives the answer produced by the generator LLM, along with the context it received
- The LLM judge calculates faithfulness and answer relevancy, as outlined below

### Faithfulness

- the LLM judge splits the answer into short statements
- the LLM judge marks each statement with a 1 (supported by the context) or a 0 (not supported)
- the score is the fraction marked with a 1

### Answer relevancy

- the judge writes 3 questions that the answer could be replying to
- we embed the questions and calculate the cosine similarity between each of them and the real question; this is the score
- if the judge flags the answer as non-committal (evasive or vague), the score is set to 0


## How I plan to measure LLM-judge alignment with human labels

### Faithfulness

I could mirror the LLM judge's working by labelling each individual statement as supported or unsupported. However, this relies on the judge breaking the answer into statements correctly (it's possible that it could miss statements). Also, if I'm comparing different LLM judges, they might split the answer into different statements, and it would be very time consuming to manually label each judge's statements for each sample. If I find that one judge is much better than the others overall, then I could manually label each claim to evaluate alignment more deeply, at least for the samples where I disagree with the judge.

Therefore, I've decided that for each sample I'll assign a faithfulness level from the following:
- fully supported
- minor unsupported detail
- major unsupported / contradictory claim

The judge's faithfulness score is between 0 and 1, so I can't compare it directly to my rating, but I could see if the scores between 0-0.33 roughly align with my lowst category, 0.33-0.66 with my middle category, and so on. Another way to calculate the correlation between my labels and the judge's is to calculate the Spearman correlation.