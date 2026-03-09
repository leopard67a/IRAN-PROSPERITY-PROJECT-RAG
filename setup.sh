#!/bin/bash
# =============================================================
#  Iran Prosperity Project — Document Q&A Setup (macOS / Linux)
# =============================================================
set -e

echo "=============================================="
echo "  Iran Prosperity Project — Document Q&A"
echo "  Setup Script"
echo "=============================================="

# --- Check Python ---
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is required. Install it from https://python.org"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python $PYTHON_VERSION"

# --- Create virtual environment ---
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

# --- Install dependencies ---
echo ""
echo "Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "Dependencies installed."

# --- Check Ollama ---
echo ""
if ! command -v ollama &> /dev/null; then
    echo "WARNING: Ollama is not installed."
    echo "  Install it from: https://ollama.com"
    echo "  Then run: ollama pull qwen2.5:7b-instruct"
    echo ""
else
    echo "Found Ollama. Checking model..."
    # Pull model if not already present
    if ! ollama list 2>/dev/null | grep -q "qwen2.5:7b-instruct"; then
        echo "Pulling qwen2.5:7b-instruct (~4.7 GB, one-time download)..."
        ollama pull qwen2.5:7b-instruct
    else
        echo "Model qwen2.5:7b-instruct is ready."
    fi
fi

# --- Check for PDFs ---
echo ""
if [ -d "data/documents" ] && ls data/documents/*.pdf 1>/dev/null 2>&1; then
    echo "PDF documents found in data/documents/"
else
    echo "NOTE: No PDFs found in data/documents/"
    echo "  Place your PDF files there and update config.yaml if needed."
    mkdir -p data/documents
fi

echo ""
echo "=============================================="
echo "  Setup complete!"
echo "=============================================="
echo ""
echo "  To start the system:"
echo "    source venv/bin/activate"
echo "    ollama serve          # (in a separate terminal)"
echo "    python -m src.main"
echo ""
echo "  Then open: http://localhost:7860"
echo ""
