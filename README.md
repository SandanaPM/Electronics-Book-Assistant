# Electronics Book Assistant

### AI-Powered Textbook Question Answering with Hybrid Retrieval-Augmented Generation

An intelligent electronics learning assistant that combines **Retrieval-Augmented Generation (RAG), semantic search, keyword-based retrieval, and neural reranking** to retrieve relevant information from electronics textbooks.

The system enables students and learners to explore electronics concepts, retrieve relevant textbook passages, verify information using document-page references, and perform numerical calculations through an integrated calculator.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Retrieval Methodology](#retrieval-methodology)
- [Performance Evaluation](#performance-evaluation)
- [Numerical Calculator](#numerical-calculator)
- [Security and Data Privacy](#security-and-data-privacy)
- [Deployment](#deployment)
- [Limitations and Future Enhancements](#limitations-and-future-enhancements)
- [License and Copyright](#license-and-copyright)

---

## Overview

Traditional textbook-based learning often requires students to search through hundreds of pages to locate relevant explanations, formulas, and technical concepts.

The Electronics Book Assistant addresses this problem through a textbook-based question-answering system.

Unlike conventional keyword-based search systems, the application combines semantic similarity and lexical relevance, followed by neural reranking.

The system is designed to:

- Understand natural-language electronics questions.
- Retrieve relevant textbook passages.
- Generate context-grounded explanations when AI generation is available.
- Display supporting textbook passages and PDF-page references.
- Support numerical expression evaluation.
- Compare baseline and improved information retrieval performance.

## Key Features

### 1. Intelligent Textbook Question Answering

- Natural-language question answering.
- Retrieval-Augmented Generation architecture.
- Context-aware responses based on textbook content.
- Source passages displayed alongside answers.
- Evidence-based fallback when AI answer generation is unavailable.

### 2. Hybrid Information Retrieval

- Dense vector search using sentence embeddings.
- BM25 keyword-based retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder-based neural reranking.
- Top-5 passage selection.

### 3. Source Verification

- Page-aware PDF extraction.
- Document-level source identification.
- PDF-page references for retrieved passages.
- Expandable source evidence.

### 4. Numerical Calculator

- Mathematical expression evaluation using SymPy.
- Support for arithmetic operations.
- Numeric result calculation.

### 5. Retrieval Evaluation

- Baseline vector-search evaluation.
- Improved hybrid-search evaluation.
- Top-5 retrieval hit-rate measurement.
- Per-question evaluation results exported to CSV.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Processing | PyMuPDF |
| Embedding Model | Sentence Transformers |
| Vector Retrieval | NumPy |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Neural Reranking | Cross-Encoder |
| Language Model Integration | OpenAI API |
| Numerical Computation | SymPy |
| Data Storage | JSON, NumPy |
| Version Control | Git and GitHub |

---

## System Architecture

The application follows a modular Retrieval-Augmented Generation architecture.

```mermaid
flowchart TD
    A["Electronics Textbook PDFs"] --> B["PDF Text Extraction"]
    B --> C["Page-Aware Text Chunking"]
    C --> D["Metadata Storage"]
    C --> E["Sentence Transformer Embeddings"]
    C --> F["BM25 Index"]

    E --> G["Dense Vector Retrieval"]
    F --> H["Keyword Retrieval"]

    G --> I["Reciprocal Rank Fusion"]
    H --> I

    I --> J["Candidate Passage Selection"]
    J --> K["Cross-Encoder Reranking"]
    K --> L["Top-5 Relevant Passages"]

    L --> M["Context Construction"]
    M --> N["LLM Answer Generation"]
    N --> O["Grounded Answer with Citations"]

    O --> P["Streamlit User Interface"]

    Q["User Numerical Expression"] --> R["SymPy Calculator"]
    R --> P
```

### Architecture Workflow

**1. Document Processing**

The system extracts text from PDF textbooks using PyMuPDF while preserving document and page information.

**2. Text Chunking**

Extracted text is divided into overlapping chunks to maintain contextual continuity.

**3. Embedding Generation**

Sentence Transformers converts text chunks into dense numerical embeddings.

**4. Hybrid Retrieval**

The system combines:
- Dense vector retrieval for semantic similarity.
- BM25 retrieval for keyword relevance.

**5. Rank Fusion**

Reciprocal Rank Fusion combines the rankings from both retrieval methods.

**6. Neural Reranking**

A cross-encoder evaluates candidate passages against the original query and ranks them by relevance.

**7. Answer Generation**

Selected passages are supplied as context to the language model when OpenAI API access is available.

If AI generation is unavailable, the application displays retrieved textbook evidence instead.

**8. User Interface**

Streamlit displays answers, retrieved passages, document information, and the numerical calculator.

---

## Project Structure

```text
Electronics-Book-Assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .gitattributes
│
├── src/
│   ├── __init__.py
│   ├── rag.py
│   └── calculator.py
│
├── scripts/
│   └── evaluate.py
│
├── evaluation/
│   └── questions.json
│
├── docs/
│   ├── DEMO_SCRIPT.md
│   └── SUBMISSION_CHECKLIST.md
│
├── data/
│   └── books/
│       └── PUT_TEXTBOOK_PDFS_HERE.txt
│
└── README.md
```

**Note:** Textbook PDFs and generated indexes are stored locally and excluded from version control.

---

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Visual Studio Code or another Python IDE.
- Optional: OpenAI API key with available API credits for AI-generated answers.

### Step 1: Clone the Repository

```bash
git clone https://github.com/SandanaPM/Electronics-Book-Assistant.git
```

Navigate into the project directory:

```bash
cd Electronics-Book-Assistant
```

### Step 2: Create a Virtual Environment

**Windows:**

```powershell
py -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Step 4: Add Textbook PDFs

Create the following local directory if it does not already exist:

```text
data/books/
```

Place the required textbook PDFs inside this directory:

```text
data/books/
├── Fiore_DC_Electrical_Circuit_Analysis.pdf
└── Fiore_Semiconductor_Devices.pdf
```

**Important:** Textbook PDFs are not included in this repository. Obtain the documents through authorized sources. Do not upload copyrighted textbooks to GitHub.

### Step 5: Configure OpenAI API (Optional)

An OpenAI API key is optional for textbook retrieval.

For AI-generated explanations, configure an API key with available API credits.

**Windows PowerShell:**

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
$env:OPENAI_MODEL="gpt-4o-mini"
```

Never commit API keys or other credentials to the repository.

**Offline retrieval:** Without an available OpenAI API key, or when AI generation is unavailable, the application can still retrieve relevant textbook passages and display source evidence. AI-generated explanations require a functioning OpenAI API account with available credits.

### Step 6: Launch the Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

---

## Running the Application

After launching the application:

1. Open the Streamlit interface.
2. Navigate to the sidebar.
3. Select **Build / refresh index** if the textbook index has not been generated.
4. Wait for PDF extraction, embedding generation, and indexing to finish.
5. Navigate to the Book Chat tab.
6. Enter an electronics-related question.
7. Review the answer or retrieved textbook evidence.
8. Expand retrieved sources to inspect supporting passages.

The first indexing operation downloads the required embedding and reranking models.

---

## Retrieval Methodology

The system implements two retrieval configurations.

### Baseline: Dense Vector Retrieval

The baseline retrieves text chunks using cosine similarity between normalized sentence embeddings.

This approach identifies semantically similar passages even when the query and textbook use different wording.

### Improved: Hybrid Retrieval with Neural Reranking

The improved retrieval pipeline combines:

1. Dense vector retrieval.
2. BM25 lexical retrieval.
3. Reciprocal Rank Fusion.
4. Candidate passage selection.
5. Cross-encoder reranking.
6. Top-5 relevant passage selection.

The improved pipeline is designed to capture both semantic meaning and exact technical terminology.

### Retrieval Comparison

| Component | Baseline | Improved |
|---|---|---|
| Semantic Search | Yes | Yes |
| BM25 Retrieval | No | Yes |
| Rank Fusion | No | Yes |
| Cross-Encoder Reranking | No | Yes |
| Final Results | Top 5 | Top 5 |

---

## Performance Evaluation

The application includes an evaluation framework to compare baseline and improved retrieval performance.

### Evaluation Dataset

The evaluation dataset is maintained in:

```text
evaluation/questions.json
```

It contains questions with expected supporting document and PDF-page labels.

### Evaluation Command

After building the document index, execute:

```bash
python -m scripts.evaluate
```

### Evaluation Metric

**Top-5 Retrieval Hit Rate**

A retrieval is counted as a hit when the expected supporting document and exact PDF page appear among the first five retrieved chunks.

Formula:

\[
HitRate@5 =
\frac{\text{Number of queries with a relevant result in top 5}}
{\text{Total number of queries}} \times 100
\]

### Results

| Retrieval Configuration | Top-5 Hit Rate |
|---|---|
| Baseline: Dense Vector Search | Pending evaluation |
| Improved: Hybrid Search + Reranking | Pending evaluation |

The evaluation script generates:

```text
evaluation/results.csv
```

This file contains retrieved pages and individual query results.

**Note:** Actual performance measurements must be obtained by running the evaluation against the supplied textbooks. Expected document and page labels must be manually verified before reporting final results. No performance improvement is assumed without experimental evidence.

---

## Numerical Calculator

The application includes a numerical calculator powered by SymPy.

It evaluates numeric mathematical expressions independently of the textbook retrieval pipeline.

**Example:**

```text
Input:  (12 - 5) / 2
Output: 3.50000000000
```

Supported operations include:

- Addition
- Subtraction
- Multiplication
- Division
- Exponentiation
- Parentheses

The calculator evaluates expressions; it does not independently derive circuit equations or verify physical units.

---

## Security and Data Privacy

The project follows basic security and repository hygiene practices.

- Textbook PDFs are excluded from Git tracking.
- API credentials are stored in environment variables.
- `.env` files are excluded through `.gitignore`.
- Generated document indexes remain local.
- No API keys are embedded in application source code.

Users should ensure that textbook documents are used and hosted only in accordance with applicable copyright and licensing permissions.

---

## Deployment

The application can be deployed using Streamlit Community Cloud or another compatible hosting platform.

### Deployment Requirements

1. Push the application source code to GitHub.
2. Connect the GitHub repository to the hosting platform.
3. Configure the application entry point as `app.py`.
4. Install dependencies using `requirements.txt`.
5. Configure `OPENAI_API_KEY` through the hosting platform's secret management if AI-generated answers are required.
6. Provide textbook documents through an authorized, private deployment mechanism.
7. Test the deployed application and its retrieval functionality.

**Deployment consideration:** The repository intentionally excludes textbook PDFs. A deployment must therefore provide authorized access to the documents separately. Do not make copyrighted textbooks publicly accessible simply to enable hosting.

---

## Limitations and Future Enhancements

### Current Limitations

- Text extraction currently focuses on selectable PDF text.
- Scanned documents may require OCR processing.
- Retrieval quality depends on document quality, chunking, and evaluation labels.
- The calculator supports numeric expressions rather than complete circuit simulation.
- Generated answers depend on the availability of the configured language model.

### Future Enhancements

- OCR support for scanned electronics textbooks.
- Circuit diagram and schematic understanding.
- Multilingual question answering.
- Advanced circuit analysis and simulation.
- Personalized quizzes and practice questions.
- Conversation history and learning progress tracking.
- Expanded evaluation datasets and retrieval metrics.
- Improved citation validation and answer-confidence assessment.

---

## Conclusion

The Electronics Book Assistant demonstrates how modern information retrieval and generative AI techniques can improve access to technical educational material.

By integrating semantic search, lexical retrieval, neural reranking, document-aware citations, and numerical computation, the system provides a structured foundation for intelligent textbook-based learning.

The modular architecture also supports future improvements in document processing, retrieval accuracy, and educational functionality.

---

## License and Copyright

No open-source license has been applied to this repository. All rights are reserved.

The source code is publicly available for viewing. Public availability does not automatically grant permission to copy, modify, distribute, or commercially use the code.

Textbook content remains the property of its respective copyright holders. Textbook PDFs are not included in this repository and must not be redistributed without appropriate permission.

Third-party libraries, models, and dependencies remain subject to their respective licenses and terms.