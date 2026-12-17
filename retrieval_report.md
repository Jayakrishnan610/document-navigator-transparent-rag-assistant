# Document Navigator – Retrieval and Evaluation Report

## Setup

- **PDFs:** 10
- **Chunk size:** 500
- **Overlap:** 50
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector index:** FAISS
- **LLM:** GPT-4o-mini
- **Evaluation framework:** RAGAS 0.4.4

## Metrics

### Retrieval Evaluation

| Metric         | Result       |
|----------------|--------------|
| Top-3 Hit Rate | 100% (15/15) |
| Top-5 Hit Rate | 100% (15/15) |

*The implemented metric checks whether the expected source appears in the top-k results. This is technically Hit Rate@K rather than conventional Precision@K.*

### Answer Evaluation

- **Exact key-phrase matching:** 60% (9/15)

### RAGAS Evaluation

| Metric             | Average|
|--------------------|-------:|
| Faithfulness       | 0.9000 |
| Answer Relevancy   | 0.8176 |
| Context Precision  | 0.9889 |
| Context Recall     | 1.0000 |
| Answer Correctness | 0.8628 |

RAGAS evaluates answer support, relevance, retrieved context quality and answer correctness using model-based judgements.

## Examples (Good)

- **Q:** What is the standard delivery timeline?
- **Retrieved:** `policy_shipping_returns.pdf`
- **Answer:** The standard delivery takes 3–6 business days depending on location [1].
- **Observation:** The answer is supported by the retrieved context and includes a citation.

## Examples (Failures)

- **Q:** Why use chunk overlap?
- **Retrieved:** `guide_chunking_strategy.pdf`, `guide_rag_basics.pdf`
- **Answer:** Chunk overlap can improve recall but increases index size [2].
- **Why it failed:** The answer omitted the direct explanation that overlap preserves context across chunk boundaries, although this information was retrieved.
- **Fix attempted:** No changes were made; the issue was documented.

## Additional Observations

- Q04 and Q05 received unexpectedly low Faithfulness scores despite being supported by retrieved evidence.
- Q05 received 0.0000 Answer Relevancy despite directly answering the question.
- Q10 received a relatively low Answer Correctness score despite being semantically equivalent to its reference.
- Q13 contained additional escalation conditions supported by the retrieved context.

These cases show that automatic evaluation can disagree with manual evidence inspection. Original scores were retained.

## Limitations

1. The evaluation dataset contains only 15 questions.
2. Exact phrase matching may penalise correct answers with different wording.
3. LLM-based evaluation scores may not always agree with manual assessment.
4. Larger datasets are needed for more reliable evaluation.

## Conclusion

The system achieved 100% Hit Rate@3 and Hit Rate@5. Exact key-phrase matching achieved 60%, while RAGAS provided additional insights into answer and retrieval quality.

Manual inspection identified an answer-completeness issue in Q09 and some inconsistencies in automated evaluation. Overall, the system demonstrates strong retrieval performance with opportunities to improve answer completeness and evaluation reliability.
