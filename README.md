# Document Navigator – A Transparent RAG Assistant

A local PDF Question-Answering application built using **Retrieval-Augmented Generation (RAG)**. The system allows users to ask questions about PDF documents and receive evidence-based answers with citations, retrieval details, and confidence checks.

Unlike a basic chatbot, Document Navigator makes its answering process transparent by showing the retrieved document chunks, similarity scores, source information, and evidence validation results.

## 1. Project Overview

Document Navigator is designed to answer questions from a collection of PDF documents while reducing unsupported or fabricated responses.

The application follows a RAG pipeline:

1. PDF document ingestion and text extraction.
2. Text chunking with overlapping context.
3. Text embedding generation.
4. FAISS vector database creation.
5. Similarity-based document retrieval.
6. Retrieval confidence checking.
7. Evidence validation.
8. Answer generation with citations.
9. Retrieval and evaluation reporting.

## 2. Key Features

- **PDF Question Answering:** Ask questions about the available PDF documents.
- **Document Retrieval:** Retrieve relevant document chunks using FAISS similarity search.
- **Confidence Checking:** Use a distance threshold to identify potentially irrelevant retrieval results.
- **Evidence Validation:** Check whether retrieved context contains sufficient evidence before generating an answer.
- **Cited Answers:** Generate answers with references to their source documents.
- **Retrieval Transparency:** Display source filenames, page numbers, chunk IDs, similarity scores, and retrieved text.
- **Fallback Handling:** Avoid generating answers when retrieval confidence or evidence is insufficient.
- **Evaluation:** Evaluate retrieval quality, answer matching, and RAG performance using RAGAS.
- **Streamlit Interface:** Interact with the complete application through a local web interface.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| PDF Extraction | PyMuPDF |
| Text Chunking | LangChain Text Splitters |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Database | FAISS |
| LLM | GPT-4o-mini |
| RAG Framework | LangChain |
| Evidence Validation | Pydantic structured output |
| Frontend | Streamlit |
| Evaluation | RAGAS, Pandas |
| Environment Management | Python Virtual Environment |

## 4. Project Structure

```text
Document_Navigator/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── pdfs/
│   └── eval_set.csv
│
├── evaluation/
│   ├── reference_answers.csv
│   ├── ragas_dataset.csv
│   └── ragas_results.csv
│
├── src/
│   ├── chunking.py
│   ├── embedding.py
│   ├── evaluate_answers.py
│   ├── evaluate_ragas.py
│   ├── evaluate_retrieval.py
│   ├── faiss_db.py
│   ├── load_faiss.py
│   ├── pdf_loader.py
│   ├── prepare_ragas_data.py
│   ├── prompt.py
│   ├── rag_pipeline.py
│   └── retrieval.py
│
├── tests/
├── archive/
│   └── development_scripts/
│
├── vector_db/
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

### Prerequisites

- Python 3.13
- An OpenAI API key
- Git

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Document_Navigator
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

Replace the placeholder with your own API key.

**Important:** Never commit your `.env` file or expose your API key publicly.

### Step 5: Prepare the vector database

The application requires the FAISS vector database generated from the PDF documents.

Follow the project's document ingestion and embedding workflow to create the local vector index before running the application.

## 6. Running the Application

From the project root, activate the virtual environment and execute:

```bash
streamlit run app/app.py
```

The application opens in your browser.

Enter a question related to the available PDF documents and click Submit.

The interface displays the generated answer, confidence information, evidence validation, citations, and retrieved document chunks.

## 7. Evaluation

The project uses three evaluation approaches.

### A. Retrieval Evaluation

The evaluation dataset contains 15 questions with expected source citations.

The retrieval evaluation checks whether the expected source document appears within the top-k retrieved results.

| Metric | Result |
|---|---:|
| Top-3 Hit Rate | 100% (15/15) |
| Top-5 Hit Rate | 100% (15/15) |

**Note:** The implementation measures whether the expected source appears in the top-k results. This is Hit Rate@K (or Success Rate@K), rather than conventional Precision@K.

### B. Exact Answer Evaluation

A lightweight key-phrase matching approach compares generated answers against reference answers.

| Metric | Result |
|---|---:|
| Exact Key-Phrase Match | 60% (9/15) |

This metric is strict string matching and does not fully capture semantic equivalence.

### C. RAGAS Evaluation

RAGAS 0.4.4 is used to evaluate answer quality and retrieval context across five metrics.

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.9000 |
| Answer Relevancy | 0.8176 |
| Context Precision | 0.9889 |
| Context Recall | 1.0000 |
| Answer Correctness | 0.8628 |

Scores are averages across the 15 evaluation questions.

## 8. Limitations

- Evaluation uses a relatively small dataset of 15 questions.
- Results depend on the quality and coverage of the source documents.
- Exact key-phrase matching may mark semantically correct answers as incorrect.
- LLM-based evaluation metrics may produce inconsistent judgments.
- The system currently operates using a locally prepared PDF collection and FAISS index.
- OpenAI API access is required for embedding generation, answer generation, and RAGAS evaluation.

## 9. Future Improvements

- Expand the evaluation dataset.
- Improve answer completeness and citation validation.
- Explore alternative retrieval strategies.
- Improve confidence threshold calibration.
- Add support for larger document collections.
- Enhance automated testing and evaluation.

## 10. Dataset Acknowledgement

The project uses a synthetic, test-only PDF dataset supplied as part of the training project data pack.

The dataset contains 10 one-page synthetic PDFs and an evaluation set of 15 questions.

The original dataset documentation and retrieval report template are retained as project reference materials.

---

**Project:** Document Navigator – A Transparent RAG Assistant  
**Framework:** Retrieval-Augmented Generation (RAG)  
**Interface:** Streamlit  
**Evaluation:** Retrieval Metrics, Exact Answer Matching, RAGAS
