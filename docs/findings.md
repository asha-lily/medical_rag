# Initial end-to-end tests

#### Test case 1

- **Question:** "How much ibuprofen should I take?"
- **Answer:** "I don't have enough information to answer that question confidently based on the available documents. The question asks for a specific amount of ibuprofen to take, but there is no clear answer provided in the context. The documents provide general dosage guidelines and potential side effects, but not a specific recommendation for an individual taking ibuprofen."

This is a good response; the model admits that it doesn't know instead of making something up or returning irrelevant information, and it provides details about why it can't answer the question. The system prompt specifically says `If the context does not contain enough information to answer the question confidently, say "I don't have enough information to answer that question based on the available documents."`

When I build an evaluation set I will include several examples like this.


#### Test case 2

- **Question:** "What are the side effects of paracetamol?"
- **Answer:** "According to the information provided in the document [1] Source: paracetamol_PIL.pdf, page 3, the possible side effects of paracetamol are:

    * Skin rashes or other signs of allergic reaction such as itching, swelling of the lips, tongue or throat, or difficulty in breathing
    * Unexpected bruising or bleeding, persistent tiredness, or increase in the number of infections (e.g. sore throats) which you get.
    * These are possible signs of changes in the blood.

    Additionally, some side effects are more likely if you have experienced them before when taking other painkillers such as ibuprofen and aspirin:

    * Breathing problems
    * Nausea

    The document also mentions that breathing problems may be more likely if you have a history of experiencing this symptom while taking other painkillers (section [3] on page 3).

    It is worth noting that the source explicitly states that side effects are rare with paracetamol, but not everybody gets them."


This answer is relevant to the question and the source document and page number cited are correct. The first 3 bullet points are copied word-for-word from the original document. 

However, the answer leaves out some information which I would consider important:
- "Stop taking the tablets and contact your doctor immediately if you notice...". In the original document this appears before the 3 bullet points that this answer quotes. This provides an important instruction for the patient.

Manually reviewing question-answer pairs highlights issues like this which might warrant adding additional details to the prompt. For example, to address this particular issue I could add something like "Pay attention to the severity of side effects listed in the document. If the document suggests an action for the patient to take given a specific side effect, please raise this with the patient". This change to the prompt would of course need to be carefully tested by re-running the evaluation pipeline.


#### Test case 3

- **Question:** "Can I take ibuprofin while breastfeeding?"
- **Answer:** "I don't have enough information to answer that question based on the available documents.

The only relevant section regarding breastfeeding is [2] paracetamol_PIL.pdf, page 2, which states that "You can take paracetamol while breastfeeding." However, ibuprofen's safety during breastfeeding is not mentioned in the provided source documents."

```
Sources:
  [1] ibuprofen_PIL.pdf, page 4 (Pregnancy, breast-feeding and fertility)
  [2] paracetamol_PIL.pdf, page 2 (Pregnancy and breastfeeding)
  [3] cetirizine_PIL.pdf, page 2 (Pregnancy and breast-feeding)
  [4] motion_sickness_PIL.pdf, page 1 (Pregnancy and breast-feeding)
  [5] motion_sickness_PIL.pdf, page 2 (Pregnancy and breast-feeding)]
```

It's interesting that only one of the sources are the ibuprofen document. The referenced page is not the only part of the document that references breast feeding, so it seems that not all relevant chunks have been retrieved from this document, and chunks from other documents are deemed more relevant.

The relevant chunks in `ibuprofen_PIL.pdf` are:

```
{'chunk_index': 0, 'page': 1, 'source': 'ibuprofen_PIL.pdf', 'medicine_name': 'Ibuprofen', 'chunk_id': 'ibuprofen_PIL.pdf#5.0', 'heading': 'Do not takeIbuprofen', 'section_index': 5}
Medicine: Ibuprofen
Section: Do not takeIbuprofen

If you are allergic to ibuprofen or any of the other ingredients of this medicine (listed in section6).
if you have had allergic reactions such as asthma, runny nose, itchy skin rash or swelling of the lips, face, tongue, or throat after you have taken medicines containing acetylsalicylic acid (such as aspirin) or other medicines for pain and inflammation(NSAIDs)
If you have suffered from gastrointestinal bleeding or perforation related to previous use of drugs for pain and inflammation(NSAIDs)
If you are suffering from an ulcer or bleeding in the stomach or small intestine (duodenum) or if you have had two or more of these episodes in thepast
If you suffer from severe liver, kidney or heartproblems
If you pregnant, planning to become pregnant or breastfeeding
If you are suffering from significant dehydration (caused by vomiting, diarrhoea or insufficient fluid intake)
If you have any active bleeding (including in thebrain)
Have a condition which increases your tendency tobleeding
```

```
{'medicine_name': 'Ibuprofen', 'chunk_id': 'ibuprofen_PIL.pdf#6.0', 'page': 1, 'heading': 'Warnings and precautions', 'source': 'ibuprofen_PIL.pdf', 'chunk_index': 0, 'section_index': 6}
Medicine: Ibuprofen
Section: Warnings and precautions

Talk to your doctor before taking Ibuprofen
if you have Systemic Lupus erythematosus (SLE) or mixed connective tissuediseases
if you have inherited a disorder of the red blood pigment haemoglobin(porphyria)
if you have chronic inflammatory intestinal diseases such as inflammation of the colon with ulcers (ulcerative colitis), inflammation affecting the digestive tract (Crohn's disease) or other stomach or intestinal diseases
if you have disturbances in the formation of bloodcells
if you have problems with normal blood clottingmechanism
if you suffer from allergies, hay fever, asthma, chronic swelling of nasal mucosa, sinuses, adenoids, or chronic obstructive disorders of the respiratory tract because the risk for developing narrowing of the airways with difficulty in breathing (bronchospasm) isgreater
if you have liver, kidney, or heartproblems
if you have justhad majorsurgery
if you are in the first six months ofpregnancy
if you arebreast-feeding
```

A potential reason why these chunks weren't retrieved is that 'breast feeding' is referenced in only one of a long list of bullet points so it likely carries little weight in the embedding of the whole chunk.

There's also the misspelling of `ibuprofen` as `ibuprofin`. When this is spelled correctly in the query, the answer is almost identical. However, the sources are not. While `ibuprofen_PIL.pdf` only appeared once in the list of 5 sources for the question with the misspelling, this time it appeared 4 times.

```
Sources:
  [1] ibuprofen_PIL.pdf, page 4 (Pregnancy, breast-feeding and fertility)
  [2] paracetamol_PIL.pdf, page 2 (Pregnancy and breastfeeding)
  [3] ibuprofen_PIL.pdf, page 1 (Do not takeIbuprofen)
  [4] ibuprofen_PIL.pdf, page 1 (Do not takeIbuprofen)
  [5] ibuprofen_PIL.pdf, page 3 (Other precautions)
```
