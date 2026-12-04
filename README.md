# 🤖 Trini AI — Intelligent Document Analyzer

> A Retrieval-Augmented Generation (RAG) app that answers questions about your documents in plain English, explained as if you're 15, with numbered citations back to the source pages.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)](https://streamlit.io)
[![Pinecone](https://img.shields.io/badge/VectorDB-Pinecone-green)](https://pinecone.io)
[![Gemini](https://img.shields.io/badge/LLM-Gemini-orange)](https://ai.google.dev)

## Live demo

**<https://trini-ai.streamlit.app/>**

Accepts PDF, DOCX and TXT uploads up to 10 MB. Uploads are private to your session and deleted within 5 hours. It runs on Gemini's free tier, so it may hit the daily limit.

---

## Results

How well does Trini AI find the right page? 55 questions were written by hand by the project owner (40 answerable, 15 unanswerable) over 4 openly licensed documents. A retrieved chunk counts as correct if it comes from a gold page. Retrieval is scored on the 40 answerable questions (n=40). Source: `eval/results/2026-11-15-legacy-current.json` (dense and rerank) and `eval/results/2026-11-22-legacy-mmr-rerank.json` (MMR after fix).

| Stage | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| Dense top 30 | 40 | 25.0% | 50.0% | 72.5% | 82.5% | 0.428 |
| Cross-encoder rerank | 40 | 52.5% | 80.0% | 85.0% | 92.5% | 0.656 |
| MMR top 5 (final) | 40 | 52.5% | 80.0% | 82.5% | n/a | 0.640 |

Hit@k is the share of questions with a correct chunk in the top k. MRR@10 is the mean of 1 / (rank of the first correct chunk). MMR returns only 5 chunks, so its Hit@10 is n/a.

**Key finding.** Reranking lifts Hit@1 from 25.0% to 52.5%, The final MMR step used to re-score by plain similarity and dropped Hit@5 to 62.5%. It now uses the cross-encoder scores for relevance (decision A11 in `docs/decisions.md`) and keeps Hit@5 at 82.5% vs 85.0% for rerank alone (one question of 40, within noise).

**Sanity checks (both pass).**
- Negative control: scoring each question against another question's results drops MRR@10 (dense 0.428 to 0.193, rerank 0.656 to 0.256, MMR 0.375 to 0.145; MMR numbers are from the pre-fix run).
- Fault injection: an answer citing a non-existent source `[9]` was flagged.

**Answer quality is partial.** Only 4 of 55 questions have been answered so far (free-tier quota: 20 requests/day); the full run is in progress. On those 4: all citations valid in 4/4 answers, 90.9% of 11 claims supported, 1 answer truncated by the output cap, 0 false refusals. Groundedness is judged by an LLM (gemini-3.6-flash); judge agreement with human grading is not yet measured. Latency was measured on a laptop CPU, not the server.

**Limitations:** small sample, a single annotator, page-level relevance, and review flagging is not available in this version. The full write-up, including the latency table, is on the Evaluation page (`pages/evaluation.py`).

---

## How it's evaluated

The harness lives in `eval/`. The gold set is `eval/gold_set.json`.

```bash
python -m eval.run_eval --backend legacy --config current [--retrieval-only] [--shuffle-retrieval] [--inject-fault]
python -m eval.label_helper check
```

- `--retrieval-only` skips generation and judging (no LLM calls).
- `--shuffle-retrieval` runs the negative control.
- `--inject-fault` runs the fault-injection check.
- `eval/agreement.py` computes judge-vs-human agreement (percent and Cohen's kappa).

Results are written to `eval/results/`. Design decisions are in `docs/decisions.md`.

---

## Privacy

- Uploads are private to the visitor's session (one Pinecone namespace per upload) and are deleted on Clear & Start Over, on the visitor's next upload, or automatically within 5 hours. Don't upload confidential documents.
- API keys live in the host's secrets, never in the image or the repo.

---

## Roadmap

See [docs/roadmap.md](docs/roadmap.md).

---

## 📌 Why Trini?

Many LLM document tools make up facts or don't say where an answer came from. Trini only answers from text it retrieved from your document. It cites every specific fact as `[1]`, `[2]`, … and each number points to a file and page. If the document doesn't contain the answer, Trini says so instead of guessing.

---

## ✨ Features

- **Chat interface.** Upload a document with the ➕ button and ask follow-up questions in a chat thread. Each answer comes with expandable source citations.
- **Block-level PDF parsing.** A PyMuPDF parser reads text blocks in reading order (top to bottom, left to right) and strips repeated headers and footers.
- **OCR fallback.** Pages with little or no extractable text are run through Tesseract OCR automatically.
- **Token-aware chunking.** `tiktoken` (`cl100k_base`) splits text into 750-token chunks with a 150-token overlap.
- **Private per-upload storage.** Chunks are embedded with `all-MiniLM-L6-v2` (384 dimensions) and upserted into Pinecone, one private namespace per upload. Queries only search your namespace. It is deleted on Clear & Start Over, on your next upload, or within 5 hours (in-app purge plus a scheduled GitHub Actions job).
- **Two-stage retrieval.** Pinecone returns 30 candidates, a cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranks them, and Maximal Marginal Relevance (MMR, λ = 0.7) picks the 5 most relevant and diverse chunks.
- **Grounded generation.** Gemini writes the answer at temperature 0.2, following a citation-enforcing prompt.
- **Whole-document summaries.** Asking for a summary or overview skips retrieval and sends 12 chunks spread evenly across the document to Gemini, so the summary covers the whole document.
- **Conversation memory.** The full chat history is sent with each question, so follow-ups like "give me an example of it" resolve to the earlier topic.
- **Teaching-style answers.** Answers cover the definition, how it works, why it matters and examples. Illustrations are clearly marked and uncited.
- **Resilience.** Busy Gemini responses are retried with backoff, then a fallback model is tried. Clear busy and quota messages are shown.
- **Graceful degradation.** If Gemini is unreachable or has no valid key or credentials, Trini still shows the most relevant raw excerpts with their citations.
- **Developer console (local only, hidden on the public site).** A second page (`pages/debug.py`) shows every pipeline step: extraction report, chunk previews, a chunk-boundary audit, adjustable retrieval settings, and a Pinecone connection check.

---

## 🏗️ Architecture

```
Upload (PDF / DOCX / TXT)
      ↓
core/loader.py     PyMuPDF block parser  (+ Tesseract OCR for weak pages)
      ↓
core/splitter.py   tiktoken chunker  (750 tokens, 150 overlap)
      ↓
core/embeddings.py all-MiniLM-L6-v2 → 384-dim vectors → Pinecone upsert
                   (into this upload's private namespace)
      ↓
   ── user asks a question ──
      ↓
core/embeddings.py Pinecone query  (top 30, same namespace)
      ↓
core/reranker.py   Cross-encoder rerank
      ↓
core/embeddings.py MMR diversity filter  (top 5, λ = 0.7)
      ↓
core/rag.py        Gemini (+ chat history)  →  ELI15 answer with [1][2] citations
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Frontend | Streamlit (multipage) |
| LLM | Gemini 3.8 Flash by default via Google AI Studio (`google-genai`), optional Vertex AI; fallback model `gemini-3.5-flash-lite` |
| Vector database | Pinecone (384-dim, cosine, one private namespace per upload) |
| Embeddings | SentenceTransformers: `all-MiniLM-L6-v2` |
| Reranker | Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Retrieval math | NumPy (MMR) |
| Parsing | PyMuPDF, python-docx, python-pptx, pandas/openpyxl, requests + BeautifulSoup (URLs, developer console) |
| OCR | Tesseract via pytesseract + Pillow |
| Chunking | tiktoken (`cl100k_base`) |
| Config | python-dotenv |
| Testing | unittest |
| Evaluation | Custom harness in `eval/` with an LLM judge (Gemini) |
| Hosting | Streamlit Community Cloud (Dockerfile also provided) |
| Automation | GitHub Actions: purge expired uploads every 30 minutes |


---

## 📄 Supported Inputs

| Interface | Formats |
|---|---|
| Main chat (`app.py`) | PDF, DOCX, TXT |
| Developer console (`pages/debug.py`) | PDF, DOCX, TXT, PPTX, XLSX, and web URLs |

Uploads are capped at **32 MB** by Streamlit (`.streamlit/config.toml`); the chat app additionally rejects files over **10 MB**.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- A [Pinecone](https://www.pinecone.io/) account and API key
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/) (or, optionally, a Google Cloud project with Vertex AI and the `gcloud` CLI)
- **Tesseract OCR** installed system-wide, which is only needed for scanned PDFs:
  - Windows: [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) (add it to `PATH`)
  - macOS: `brew install tesseract`
  - Debian/Ubuntu: `sudo apt install tesseract-ocr`
- Docker (optional, for testing the container locally)

### 1. Create the Pinecone index

Create a **serverless** index in the Pinecone console with these settings:

| Setting | Value |
|---|---|
| Name | `trini-ai` (or whatever you set in `PINECONE_INDEX_NAME`) |
| Dimensions | **384** (must match `all-MiniLM-L6-v2`) |
| Metric | **cosine** |

### 2. Install

```bash
git clone https://github.com/niyatidpatil/Trini-AI-Document-Analyzer.git
cd Trini-AI-Document-Analyzer

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

The first run downloads the embedding and reranker models from Hugging Face, which takes a few hundred MB.

### 3. Configure

```bash
cp .env.example .env
```

Then fill in `.env`. It's loaded automatically by `python-dotenv` in local development.

| Variable | Required | Default | Description |
|---|---|---|---|
| `PINECONE_API_KEY` | ✅ | (none) | Your Pinecone API key |
| `PINECONE_INDEX_NAME` | | `trini-ai` | Pinecone index to read and write |
| `GEMINI_PROVIDER` | | `vertex` | `aistudio` (API key) or `vertex` (Google Cloud credentials) |
| `GEMINI_API_KEY` | with `aistudio` | (none) | AI Studio API key |
| `GEMINI_MODEL` | | `gemini-2.0-flash` | Gemini model name. That default is shut down, so set a current model (the eval used `gemini-3.8-flash`). |
| `GEMINI_FALLBACK_MODEL` | | (none) | Optional, e.g. `gemini-3.5-flash-lite`. Used only after the primary model returns transient errors (503/500/timeout) 3 times. |
| `GEMINI_TIMEOUT_MS` | | `180000` | Client timeout; the SDK also sends it as the server deadline |
| `GEMINI_THINKING` | | `low` | Thinking level sent on the AI Studio path: `minimal`, `low`, `medium`, `high`, `off` (= minimal) or `default` (send nothing) |
| `GEMINI_MAX_OUTPUT_TOKENS` | | `4096` | Output token limit (thinking tokens count against it) |
| `PUBLIC_DEMO` | | (off) | `true` hides the developer console on a public deployment |
| `GCP_PROJECT`, `GCP_REGION` | with `vertex` | `genai-chatsearch`, `us-east4` | Only for the Vertex provider |
| `EMBEDDING_MODEL` | | `all-MiniLM-L6-v2` | SentenceTransformer model. If you change it, the index dimension must match. |

### 4. Authenticate with Gemini

Set `GEMINI_PROVIDER=aistudio` and `GEMINI_API_KEY` in `.env`. Or, for Vertex AI, run `gcloud auth application-default login`.

If this step is skipped, the app still runs, but answers fall back to raw excerpts instead of Gemini explanations.

### 5. Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>, click ➕ to upload a document, and start asking questions. The developer console and the Evaluation page are linked from the sidebar.

### Troubleshooting

- **`PINECONE_API_KEY is not set`.** Check that `.env` exists in the project root, or that the variable is set in your shell or host secrets.
- **Pinecone dimension mismatch.** The index must be 384-dimensional. Use the developer console's **Verify Pinecone Connection** button to check it.
- **Gemini errors or "AI explanation is unavailable".** Check `GEMINI_PROVIDER`, your key or credentials, and that `GEMINI_MODEL` is a current model. For Vertex, `find_working_region.py` checks several regions and reports which one can reach the model:
  ```bash
  python find_working_region.py
  ```
- **Scanned PDFs return no text.** Tesseract isn't installed or isn't on `PATH`.

---

## ☁️ Deployment (Streamlit Community Cloud)

Hugging Face now requires a paid plan for Docker Spaces, so the public demo runs on Streamlit Community Cloud from a fork of this repo.

- `packages.txt` installs Tesseract through apt.
- `requirements.txt` pins CPU-only PyTorch on Linux to avoid the large CUDA build.
- Set secrets in the Streamlit app settings as TOML. Streamlit exposes root-level secrets as environment variables.

```toml
PINECONE_API_KEY = "..."
GEMINI_API_KEY = "..."
GEMINI_PROVIDER = "aistudio"
GEMINI_MODEL = "..."
GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"
PINECONE_INDEX_NAME = "..."
PUBLIC_DEMO = "true"
```

## 🐳 Running with Docker (optional)

The `Dockerfile` builds a `python:3.11-slim` image with Tesseract installed and runs Streamlit on port 7860 as a non-root user. Hugging Face Docker Spaces now require a paid plan, so the live demo does not use it. Set `PUBLIC_DEMO=true` for a public deployment.

- Pass `PINECONE_API_KEY` and `GEMINI_API_KEY` as environment variables or host secrets, never bake them into the image.
- The local `.store/` and `.tmp_uploads/` folders are ephemeral. Pinecone holds the persistent vectors.
- Expired uploads are also purged by the scheduled GitHub Actions workflow `.github/workflows/purge-uploads.yml` (every 30 minutes). Add `PINECONE_API_KEY` as a GitHub repository secret (Settings > Secrets and variables > Actions) or the workflow will fail.

To test the container locally:

```bash
docker build -t trini-ai .
docker run -p 7860:7860 --env-file .env trini-ai
```

---

## 📁 Project Structure

```
Trini-AI-Document-Analyzer/
├── app.py                  # Main chat UI (upload → index → chat with citations)
├── pages/
│   ├── debug.py            # Developer console: step-by-step pipeline view
│   └── evaluation.py       # Published evaluation results
├── core/
│   ├── loader.py           # PyMuPDF block parser, OCR fallback, DOCX/PPTX/XLSX/TXT/URL loaders
│   ├── splitter.py         # Token-aware chunking (tiktoken)
│   ├── embeddings.py       # SentenceTransformer embeddings, Pinecone upsert/search, MMR
│   ├── reranker.py         # Cross-encoder reranking
│   ├── intent.py           # Summary-request detection, spread sampling
│   ├── upload_store.py     # Per-upload Pinecone namespaces and expiry purge
│   └── rag.py              # Gemini prompting, history, retries, no-LLM fallback
├── scripts/
│   └── purge_uploads.py    # Deletes expired upload namespaces (run by GitHub Actions)
├── .github/workflows/
│   └── purge-uploads.yml   # Scheduled purge every 30 minutes
├── tests/                  # unittest suite
├── eval/                   # Evaluation harness, gold set and results
├── docs/                   # decisions.md, roadmap.md
├── find_working_region.py  # Helper: finds a Vertex AI region/model that responds
├── .streamlit/config.toml  # Streamlit server settings (32 MB upload limit)
├── .env.example            # Template for local environment variables
├── Dockerfile              # Optional container image
├── packages.txt            # apt packages for Streamlit Cloud (Tesseract)
└── requirements.txt        # Pinned dependencies
```

---

## 🔒 Security Notes

- Secrets are read from environment variables only. `.env` is git-ignored.
- In production, put secrets in the host's secret store, never in the image.
- Each upload gets its own Pinecone namespace and is deleted within 5 hours (decision A12 in `docs/decisions.md`). The default namespace holds the evaluation corpus and is never purged.

---

## License

MIT, see `LICENSE`.
