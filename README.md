# Iran Prosperity Project — Document Q&A

A bilingual (English / فارسی) question-and-answer system built on top of the Iran Prosperity Project's Emergency Phase policy documents. Ask questions in either language and get answers grounded **strictly** in the source text — with per-sentence page citations and zero hallucination by design.

## Why This Exists

The Emergency Phase plan spans ~370 pages across two languages. This tool makes it easy for anyone — researchers, journalists, citizens — to explore the plan's positions on governance, economy, nuclear policy, human rights, and more, without having to read the entire document. Every answer is a direct quote from the source with a page reference you can verify yourself.

## How It Works

The system uses **Retrieval-Augmented Generation (RAG)** with a local LLM:

1. Both PDFs are split into overlapping chunks and embedded into a local vector database.
2. When you ask a question, the system detects the language and retrieves the most relevant passages from the matching document.
3. If relevant content is found, the LLM produces a strictly **extractive** answer — direct quotes with `[Page X]` citations.
4. If no relevant content is found, the system tells you so **without ever calling the LLM** — eliminating any chance of hallucination.

## Quick Start

### Prerequisites

- **Python 3.10+**
- **Ollama** — download from [ollama.com](https://ollama.com)
- ~5 GB disk space for the model + embeddings
- The two Emergency Phase PDF documents placed in `data/documents/`

### Automated Setup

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

### Manual Setup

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
| `retrieval.top_k` | `4` | Number of chunks retrieved per query |
| `retrieval.similarity_threshold` | `0.35` | Minimum cosine similarity to accept a chunk |
| `llm.temperature` | `0.1` | Low value keeps answers faithful to source |
| `ui.port` | `7860` | Local port for the web interface |

## Project Structure

```
bilingual-rag-qa/
├── config.yaml              # All tunable settings
├── requirements.txt
├── setup.sh / setup.bat     # One-click setup scripts
├── data/
│   ├── documents/           # Place your PDFs here
│   └── chroma_db/           # Vector database (auto-generated)
└── src/
    ├── main.py              # Entry point
    ├── config/              # YAML config loader
    ├── ingestion/           # PDF extraction, chunking, indexing
    ├── retrieval/           # Similarity search with threshold filtering
    ├── llm/                 # Ollama client + extractive prompts
    ├── chat/                # QA chain + language detection
    └── ui/                  # FastAPI backend + HTML chat interface
```

## Anti-Hallucination Design

This system has five layers of protection against hallucination:

1. **Similarity threshold** — chunks below 0.35 cosine similarity are discarded.
2. **No-context short-circuit** — if zero chunks pass the threshold, the system returns a "not discussed" message without ever calling the LLM.
3. **Extractive-only prompts** — the LLM is explicitly instructed to only quote from provided context, never infer or paraphrase.
4. **Low temperature (0.1)** — minimizes creative generation.
5. **Mandatory per-sentence citations** — every sentence must include a `[Page X]` reference.

## Tech Stack

- **LLM**: [Qwen 2.5](https://huggingface.co/Qwen) via [Ollama](https://ollama.com) (runs locally, no API keys)
- **Embeddings**: [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) (supports EN + FA in one vector space)
- **Vector DB**: [ChromaDB](https://www.trychroma.com/) (local, persistent)
- **PDF Extraction**: [pdfplumber](https://github.com/jsvine/pdfplumber) with RTL text correction
- **UI**: FastAPI + custom HTML/CSS/JS

## Re-indexing

If you update the PDFs or change chunking settings, delete the vector database and restart:

```bash
rm -rf data/chroma_db/
python -m src.main
```

## License

MIT — see [LICENSE](LICENSE).
