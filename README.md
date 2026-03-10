# Iran Prosperity Project — Document Q&A

A bilingual (English / فارسی) question-and-answer system built on top of the Iran Prosperity Project's Emergency Phase policy documents. Ask questions in either language and get answers grounded **strictly** in the source text — with per-sentence page citations and zero hallucination by design.

![Screenshot](docs/screenshot.png)

## Why This Exists

The Emergency Phase plan spans ~370 pages across two languages. This tool makes it easy for anyone — researchers, journalists, citizens — to explore the plan's positions on governance, economy, nuclear policy, human rights, and more, without having to read the entire document. Every answer is a direct quote from the source with a page reference you can verify yourself.

## How It Works

The system uses **Retrieval-Augmented Generation (RAG)** with a local LLM:

1. Both PDFs are split into overlapping chunks and embedded into a local vector database.
2. When you ask a question, the system detects the language and retrieves the most relevant passages using **hybrid search** (semantic + keyword).
3. Retrieved passages are **re-ranked** by a cross-encoder model for maximum relevance.
4. If relevant content is found, the LLM produces a strictly **extractive** answer — direct quotes with `[Page X]` citations.
5. A **citation verifier** checks that every page reference actually matches the retrieved sources.
6. If no relevant content is found, the system tells you so **without ever calling the LLM** — eliminating any chance of hallucination.

## Quick Start

### Option A: Docker (Recommended)

The easiest way to run the system. Requires only [Docker](https://www.docker.com/products/docker-desktop/) installed.

```bash
git clone https://github.com/leopard67a/IRAN-PROSPERITY-PROJECT-RAG.git
cd IRAN-PROSPERITY-PROJECT-RAG
docker compose up
```

That's it. Open **http://localhost:7860** in your browser. On first run, Docker will automatically download the LLM model (~4.7 GB) — this takes a few minutes, then subsequent starts are fast.

**GPU support (optional):** If you have an NVIDIA GPU, uncomment the GPU section in `docker-compose.yml` for faster inference.

### Option B: Local Setup (without Docker)

#### Prerequisites

- **Python 3.10+**
- **Ollama** — download from [ollama.com](https://ollama.com)
- ~5 GB disk space for the model + embeddings
- The two Emergency Phase PDF documents placed in `data/documents/`

#### Automated Setup

**macOS / Linux:**
```bash
chmod +x setup.sh
./setup.sh
```

**Windows:**
```
setup.bat
```

The setup script creates a virtual environment, installs dependencies, and pulls the LLM model.

#### Manual Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate.bat     # Windows

# Install dependencies
pip install -r requirements.txt

# Pull the LLM model (one-time, ~4.7 GB)
ollama pull qwen2.5:7b-instruct

# Place PDFs in data/documents/ and update config.yaml if filenames differ

# Start Ollama (in a separate terminal)
ollama serve

# Launch the app
python -m src.main
```

Then open **http://localhost:7860** in your browser.

## Configuration

All settings live in `config.yaml`:

| Setting | Default | Description |
|---|---|---|
| `llm.model` | `qwen2.5:7b-instruct` | Ollama model name. Use `qwen2.5:14b-instruct` for higher quality (slower). |
| `retrieval.top_k` | `5` | Number of chunks retrieved per query |
| `retrieval.similarity_threshold` | `0.38` | Minimum cosine similarity to accept a chunk |
| `retrieval.hybrid.enabled` | `true` | Enable hybrid search (dense + BM25). Set `false` for dense-only. |
| `retrieval.hybrid.dense_weight` | `0.6` | Weight for semantic similarity in hybrid score |
| `retrieval.hybrid.bm25_weight` | `0.4` | Weight for BM25 keyword matching in hybrid score |
| `retrieval.reranking.enabled` | `true` | Enable cross-encoder re-ranking of retrieved chunks |
| `citation_verification.enabled` | `true` | Verify that `[Page X]` citations match retrieved sources |
| `llm.temperature` | `0.1` | Low value keeps answers faithful to source |
| `ui.port` | `7860` | Local port for the web interface |

## Project Structure

```
bilingual-rag-qa/
├── config.yaml              # All tunable settings
├── docker-compose.yml       # Docker setup (app + Ollama)
├── Dockerfile
├── requirements.txt
├── setup.sh / setup.bat     # One-click setup scripts (non-Docker)
├── data/
│   ├── documents/           # Place your PDFs here
│   └── chroma_db/           # Vector database (auto-generated)
└── src/
    ├── main.py              # Entry point — wires all components
    ├── config/              # YAML config loader + settings dataclasses
    ├── ingestion/           # PDF extraction, chunking, ChromaDB indexing
    │   ├── pdf_extractor.py # Page-by-page extraction with RTL text correction
    │   ├── chunking.py      # Fixed-size overlapping chunks with section headers
    │   └── indexer.py       # ChromaDB + BM25 index builder
    ├── retrieval/           # Hybrid search + re-ranking
    │   ├── retriever.py     # ThresholdRetriever + HybridRetriever (dense + BM25)
    │   ├── bm25_index.py    # BM25 keyword search per language
    │   └── reranker.py      # Cross-encoder re-ranking (mMiniLMv2)
    ├── llm/                 # Ollama client + extractive-only prompts
    ├── chat/                # QA chain + language detection + citation verification
    │   ├── qa_chain.py      # Full RAG pipeline orchestration
    │   ├── language_detector.py
    │   └── citation_verifier.py  # Post-generation citation verification
    ├── evaluation/          # Automated quality measurement
    │   ├── generate_golden_dataset.py  # Auto-generate Q&A test pairs from chunks
    │   └── evaluator.py     # Run metrics: faithfulness, relevance, precision, citation accuracy
    └── ui/                  # FastAPI backend + HTML/CSS/JS chat interface
```

## Anti-Hallucination Design

This system has six layers of protection against hallucination:

1. **Similarity threshold** — chunks below 0.38 cosine similarity are discarded.
2. **No-context short-circuit** — if zero chunks pass the threshold, the system returns a "not discussed" message without ever calling the LLM.
3. **Extractive-only prompts** — the LLM is explicitly instructed to only quote from provided context, never infer or paraphrase.
4. **Low temperature (0.1)** — minimizes creative generation.
5. **Mandatory per-sentence citations** — every sentence must include a `[Page X]` reference.
6. **Citation verification** — after each answer, a verifier checks that every cited page actually exists in the retrieved chunks, flagging any hallucinated references.

## Evaluation

The system includes an automated evaluation pipeline to measure quality:

```bash
# Generate a golden test set (~80 Q&A pairs from the indexed documents)
python -m src.evaluation.generate_golden_dataset

# Run evaluation against the golden dataset
python -m src.evaluation.evaluator
```

Metrics measured: **Faithfulness** (are claims supported by context?), **Answer Relevance** (does the answer address the question?), **Retrieval Precision** (are retrieved chunks relevant?), **Citation Accuracy** (do page references match sources?). Results are broken down by language (EN/FA).

## Tech Stack

- **LLM**: [Qwen 2.5](https://huggingface.co/Qwen) via [Ollama](https://ollama.com) (runs locally, no API keys)
- **Embeddings**: [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) (supports EN + FA in one vector space)
- **Vector DB**: [ChromaDB](https://www.trychroma.com/) (local, persistent)
- **Hybrid Search**: Dense (ChromaDB cosine) + BM25 keyword matching with score fusion
- **Re-ranking**: [mMiniLMv2 cross-encoder](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (multilingual)
- **PDF Extraction**: [pdfplumber](https://github.com/jsvine/pdfplumber) with RTL text correction and Persian character normalization
- **UI**: FastAPI + custom HTML/CSS/JS
- **Deployment**: Docker Compose (app + Ollama containers)

## System Requirements

- **RAM:** 16 GB minimum (the 7B model uses ~8 GB)
- **Disk:** ~10 GB (model weights + embeddings + PDFs)
- **GPU:** Optional but recommended. NVIDIA GPU with CUDA speeds up inference significantly. Without a GPU, the system runs on CPU (slower but functional). On macOS, running Ollama natively (Option B) gives the best performance since it uses Metal GPU acceleration — Docker on Mac falls back to CPU.
- **OS:** Linux, macOS, or Windows (with Docker or Python 3.10+)

## Re-indexing

If you update the PDFs or change chunking settings, delete the vector database and restart:

```bash
rm -rf data/chroma_db/
python -m src.main
```

## License

MIT — see [LICENSE](LICENSE).
