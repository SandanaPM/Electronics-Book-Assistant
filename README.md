# EDIO Electronics Book Assistant
**AI & Research Internship Challenge · EDIO Labs / SVCE**

A citation-first retrieval-augmented assistant for diploma and B.E. electronics students. Ask questions against the James M. Fiore textbooks, inspect the retrieved PDF-page evidence, and evaluate retrieval quality. A SymPy calculator supports checked numeric expression evaluation.

> **Privacy and copyright:** The textbook PDFs are intentionally excluded from this repository. Obtain/use the PDFs supplied for the challenge and keep them only in the local `data/books/` folder. Do not upload them to GitHub or any public hosting service.

## Features
- Page-aware PDF extraction and overlapping text chunking with document/page metadata.
- **Baseline:** dense vector retrieval using normalized sentence embeddings.
- **Improved retrieval:** dense vector + BM25 candidate retrieval, reciprocal-rank fusion, then cross-encoder reranking (15 candidates → best 5).
- Grounded answers with document title and PDF-page citations when `OPENAI_API_KEY` is configured; low-evidence fallback instruction is included in the system prompt.
- SymPy numerical expression calculator.
- Repeatable top-5 retrieval evaluation using a shared labelled question set.

## Architecture

```mermaid
flowchart TD
    A[Fiore textbook PDFs<br/>local only] --> B[PyMuPDF extraction]
    B --> C[Page-aware chunking<br/>document + page metadata]
    C --> D[Sentence Transformer embeddings]
    C --> E[BM25 lexical index]
    D --> F[Vector retrieval]
    E --> G[BM25 retrieval]
    F --> H[Reciprocal-rank fusion]
    G --> H
    H --> I[Top 15 candidates]
    I --> J[Cross-encoder reranker]
    J --> K[Best 5 passages]
    K --> L[LLM answer + page citations]
    L --> M[Streamlit chat + sources panel]
    N[User numeric expression] --> O[SymPy calculator]
    O --> M
```

## Repository layout

```text
EDIO_Book_Assistant/
├── app.py
├── src/
│   ├── __init__.py
│   ├── rag.py
│   └── calculator.py
├── scripts/
│   └── evaluate.py
├── evaluation/
│   └── questions.json
├── data/
│   └── books/                 # local PDFs; ignored by Git
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

1. Install **Python 3.10 or 3.11** and Git.
2. Clone the repository and enter the folder:
   ```powershell
   git clone https://github.com/YOUR-USERNAME/EDIO-Book-Assistant.git
   cd EDIO-Book-Assistant
   ```
3. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Copy the two challenge textbooks into `data/books/` using these filenames:
   - `Fiore_DC_Electrical_Circuit_Analysis.pdf`
   - `Fiore_Semiconductor_Devices.pdf`

   **Do not run `git add` on these PDFs.** They are excluded by `.gitignore`.
6. (Recommended for generated answers) Create `.env` from `.env.example`, add your API key, and load it in PowerShell for the current session:
   ```powershell
   $env:OPENAI_API_KEY="YOUR_API_KEY"
   $env:OPENAI_MODEL="gpt-4o-mini"
   ```
   Never commit `.env` or expose an API key in screenshots.
7. Launch:
   ```powershell
   streamlit run app.py
   ```
8. In the app sidebar, click **Build / refresh index**. The first run downloads the embedding and reranker models. Wait until indexing completes, then ask a question.

### macOS / Linux activation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Evaluation: baseline vs improved

Run after indexing:
```powershell
python -m scripts.evaluate
```
The script evaluates the **same 10 questions** with:
- Vector-only baseline (top 5 dense-vector results).
- Improved hybrid retrieval (vector + BM25 → reciprocal-rank fusion → rerank → top 5).

A hit means the labelled supporting document **and exact PDF page** appears in the first five retrieved chunks. It writes per-question results to `evaluation/results.csv` and prints top-5 hit rates.

| Retrieval method | Top-5 hit rate |
|---|---:|
| Vector-only baseline | **Run evaluation to populate** |
| Hybrid + reranker | **Run evaluation to populate** |

**Important:** Do not claim a measured percentage until you run the evaluation against the exact challenge PDFs and inspect the labelled expected pages. The starter labels in `evaluation/questions.json` point to PDF page 1 as an initial smoke-test set; improve/verify each expected page against the actual extracted textbook PDF before treating the scores as final. Commit the completed results table and `evaluation/results.csv` after validation. This keeps the comparison reproducible and honest.

## Numerical calculator
The Calculator tab evaluates numeric expressions with SymPy (for example `(12 - 5) / 2`). It does not independently infer textbook formulas: obtain the formula from a cited textbook passage, enter the numeric expression, and verify units and assumptions.

## Deployment and reviewer access
- Deploy the app to Streamlit Community Cloud (or another approved host) from this GitHub repository.
- Set `OPENAI_API_KEY` in the host's **Secrets** settings, not in source code.
- The deployment must have access to the two challenge PDFs through an approved private mechanism. Do not commit copyrighted PDFs to make deployment work. If the hosting environment cannot securely access them, provide a reviewer-approved access method or run the app locally during the demo.
- Test the public app URL in a signed-out/private browser window.
- Test the GitHub repository URL in a signed-out/private browser window.
- Put both working URLs in the challenge submission form. Grant EDIO reviewers access if either destination is private.

## Demo checklist
1. Show the running app and ask one question about DC circuit analysis.
2. Show the generated answer and its textbook title + PDF-page citations.
3. Expand the source panel and verify the passage matches the cited page.
4. Ask a semiconductor-device question and verify its source.
5. Demonstrate a numeric expression in the Calculator tab.
6. Show the evaluation command/output and the baseline vs improved results.
7. Confirm both reviewer links open without requesting your personal login.

## Limitations and next improvements
- The starter evaluation labels require manual verification against the actual PDF pagination.
- Scanned/image-only PDF pages may require OCR; this starter extracts selectable text.
- The calculator evaluates expressions, not full circuit netlists or symbolic circuit systems.
- Add circuit-image understanding, multilingual support, component lookup, and quiz generation only after the core citation/retrieval workflow is stable.

## Submission checklist
- [ ] GitHub repository is accessible to EDIO reviewers.
- [ ] Live demo link opens for EDIO reviewers.
- [ ] Two original applicants are listed correctly (solo or team); one submission per team.
- [ ] Submission is made using the Google account invited to the form.
- [ ] README setup, architecture and measured evaluation results are complete.
- [ ] Short demo video is accessible.
- [ ] Textbook PDFs, API keys, `.env`, and generated private index files are not committed.
