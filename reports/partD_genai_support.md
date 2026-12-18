# Part D — Hybrid RAG Support Assistant & Guardrails

## 1. Hybrid Retrieval Architecture
- **Corpus:** 18 help-center articles indexed into `chroma_store/hybrid_index.joblib`.
- **Retrieval:** Lexical TF-IDF (unigrams + bigrams) fused with Dense TruncatedSVD cosine similarity via **Reciprocal Rank Fusion (RRF, k=60)**.

## 2. Golden-Set Evaluation
- **Queries Evaluated:** 16
- **Recall@3:** **0.6250**
- **MRR@3:** **0.5938**
- **Mean Lexical Groundedness:** **0.8140**

## 3. Input & Output Guardrails Verification

| Test Case | Expect Block | Actual Block | Triggered Flags | Passed |
| :--- | :--- | :--- | :--- | :--- |
| PROMPT_INJECTION | True | True | `PROMPT_INJECTION` | True |
| PII_PHONE | False | False | `PII_PHONE` | True |
| CLEAN | False | False | `NONE` | True |
