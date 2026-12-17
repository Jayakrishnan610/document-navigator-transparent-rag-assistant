# Document Navigator – Retrieval and Evaluation Report

## 1. Setup

- **PDFs:** 10
- **Chunk size:** 500
- **Chunk overlap:** 50
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector index:** FAISS
- **LLM:** GPT-4o-mini
- **Evaluation framework:** RAGAS 0.4.4
- **Evaluation questions:** 15

## 2. Evaluation Metrics

### 2.1 Retrieval Evaluation

| Metric | Result |
|---|---:|
| Hit Rate@3 | 100% (15/15) |
| Hit Rate@5 | 100% (15/15) |

The implemented evaluation checks whether the expected source appears among the top-k retrieved results. Therefore, these results represent Hit Rate@K rather than conventional Precision@K.

### 2.2 Answer Evaluation

- **Exact key-phrase matching:** 66.67% (10/15)

This evaluation checks whether expected key phrases appear in generated answers after basic text normalization. It may not recognize semantically correct answers that use different wording.

### 2.3 RAGAS Evaluation

| Metric | Average |
|---|---:|
| Faithfulness | 0.9667 |
| Answer Relevancy | 0.8194 |
| Context Precision | 0.9889 |
| Context Recall | 1.0000 |
| Answer Correctness | 0.7881 |

RAGAS evaluates answer support, relevance, retrieved context quality, and answer correctness using model-based judgments.

## 3. Successful Examples

### Example 1 – Delivery Timeline (Q01)

- **Question:** What is the standard delivery timeline?
- **Retrieved source:** `policy_shipping_returns.pdf`
- **Answer:** The standard delivery takes 3–6 business days depending on location.
- **Observation:** The answer is supported by the retrieved document and includes a citation.

### Example 2 – Return Window (Q02)

- **Question:** What is the return window for most products?
- **Retrieved source:** `policy_shipping_returns.pdf`
- **Answer:** Most products can be returned within 7 days if unused and in original packaging.
- **RAGAS Answer Correctness:** 0.9907
- **Observation:** The answer includes the return period and its conditions.

### Example 3 – Payment Methods (Q04)

- **Question:** Name two accepted payment methods.
- **Retrieved source:** `policy_payments_security.pdf`
- **Answer:** Two accepted payment methods are cards and UPI.
- **RAGAS Answer Correctness:** 0.9777
- **Observation:** The answer directly addresses the question using retrieved evidence.

### Example 4 – Precision@k (Q07)

- **Question:** What does Precision@k measure?
- **Retrieved source:** `guide_evaluation_metrics.pdf`
- **Answer:** Precision@k measures how many of the top-k retrieved chunks are relevant.
- **RAGAS Answer Correctness:** 0.9985
- **Observation:** The generated answer closely matches the reference answer.

### Example 5 – Retrieval Logging (Q15)

- **Question:** What should be logged for debugging retrieval?
- **Retrieved source:** `guide_logging_monitoring.pdf`
- **Answer:** For debugging retrieval, you should log retrieval traces, including the query, top-k sources, and similarity scores.
- **RAGAS Answer Correctness:** 0.9668
- **Observation:** The answer correctly identifies the important retrieval logging information.

## 4. Failure and Evaluation Review Examples

### Example 1 – Incomplete Chunk Overlap Explanation (Q09)

- **Question:** Why use chunk overlap?
- **Retrieved sources:** `guide_chunking_strategy.pdf`, `guide_rag_basics.pdf`
- **Generated answer:** Chunk overlap can improve recall but increases index size.
- **Expected answer:** Chunk overlap helps preserve context across chunk boundaries.
- **RAGAS Answer Correctness:** 0.1704
- **Issue:** The answer omitted the direct explanation of preserving context across chunk boundaries, even though the information was retrieved.
- **Observation:** This is an answer-completeness issue rather than a retrieval failure.

### Example 2 – Cash on Delivery Evaluation Disagreement (Q05)

- **Question:** When is Cash on Delivery available?
- **Generated answer:** Cash on Delivery may be available for eligible pin codes and products.
- **RAGAS Answer Relevancy:** 0.0000
- **RAGAS Answer Correctness:** 0.9920
- **Issue:** The answer directly addresses the question and has a high correctness score, but Answer Relevancy returned zero.
- **Observation:** This demonstrates a disagreement between automated evaluation metrics.

### Example 3 – Hybrid Retrieval Wording (Q10)

- **Question:** What is hybrid retrieval?
- **Generated answer:** Hybrid retrieval merges BM25 and vector search for better coverage.
- **Expected answer:** Hybrid retrieval combines BM25 and vector search for better coverage.
- **RAGAS Answer Correctness:** 0.6195
- **Issue:** The generated answer is semantically equivalent to the reference, but received a relatively low correctness score.
- **Observation:** Automated evaluation may be sensitive to wording differences.

### Example 4 – Escalation Conditions (Q13)

- **Question:** When should a support issue be escalated to a human agent?
- **Generated answer:** A support issue should be escalated to a human agent when identity verification is required.
- **Retrieved evidence:** The source also mentions fraud, repeated failed refunds, and threats of legal action.
- **RAGAS Answer Correctness:** 0.4938
- **Issue:** The generated answer included one valid condition but omitted other relevant escalation conditions.
- **Observation:** This is another answer-completeness issue despite successful retrieval.

### Example 5 – Payment Data Privacy (Q12)

- **Question:** Give one privacy best practice for payment data.
- **Generated answer:** Do not store full card numbers; use tokenization through payment providers.
- **Expected answer:** Do not store full card numbers; use tokenization via payment providers.
- **RAGAS Answer Correctness:** 0.5808
- **Issue:** The answer is semantically equivalent to the reference but received a relatively low correctness score.
- **Observation:** This is an evaluation review case, not a confirmed factual error.

## 5. Additional Observations

- Q04 received a Faithfulness score of 1.0 despite the earlier report recording a lower score. The latest results are used in this report.
- Q05 received zero Answer Relevancy despite directly answering the question.
- Q03 received a Context Precision score of approximately 0.8333, while its other major evaluation scores were high.
- Q09 had the lowest Answer Correctness score because its answer omitted an important part of the expected explanation.
- Q13 demonstrates that retrieving relevant evidence does not guarantee that the answer includes every relevant condition.
- Automated evaluation results do not always fully agree with manual evidence inspection.

## 6. Retrieval Configuration and Improvements

The final implementation uses:

- Chunk size: 500
- Chunk overlap: 50
- Retrieval top-k: 3
- Embedding model: `text-embedding-3-small`
- Vector index: FAISS

The chunking configuration was selected to balance context preservation and retrieval relevance. Overlap helps preserve information across chunk boundaries.

The evaluation identified answer completeness as an area for improvement. Q09 and Q13 show that the answer-generation prompt could be improved to encourage complete answers when multiple relevant details are present in the retrieved context.

The project did not include a documented comparison of alternative chunk sizes, overlap values, or retrieval strategies. Therefore, the current configuration is reported as the final implementation rather than a proven optimal configuration.

## 7. Limitations

1. The evaluation dataset contains only 15 questions.
2. Exact key-phrase matching may penalize correct answers with different wording.
3. LLM-based evaluation scores may not always agree with manual assessment.
4. The current retrieval evaluation measures Hit Rate@K rather than conventional Precision@K.
5. Larger evaluation datasets and additional experiments are needed for more reliable conclusions.
6. Alternative chunking and retrieval configurations have not been systematically compared.

## 8. Conclusion

The Document Navigator achieved 100% Hit Rate@3 and Hit Rate@5 across the 15-question evaluation set. Exact key-phrase matching achieved 66.67%.

RAGAS results showed high Faithfulness (0.9667), Context Precision (0.9889), and Context Recall (1.0000). Answer Relevancy was 0.8194, while Answer Correctness was 0.7881.

Manual inspection identified answer-completeness issues in Q09 and Q13, along with disagreements between automated evaluation metrics and semantically correct answers.

Overall, the project demonstrates a functional PDF-based RAG system with transparent retrieval, source citations, confidence handling, and multiple evaluation methods. Further improvements can focus on answer completeness, evaluation reliability, and conventional Precision@K measurement.

## 9. Project Repository

GitHub: https://github.com/Jayakrishnan610/document-navigator-transparent-rag-assistant