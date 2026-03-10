#!/bin/bash
set -e

OLLAMA_URL="${OLLAMA_BASE_URL:-http://ollama:11434}"
MODEL="${OLLAMA_MODEL:-qwen2.5:7b-instruct}"

echo "============================================"
echo "  Iran Prosperity Project — Document Q&A"
echo "============================================"
echo ""

# Wait for Ollama to be ready
echo "Waiting for Ollama at ${OLLAMA_URL} ..."
until curl -sf "${OLLAMA_URL}/api/tags" > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is ready."

# Check if model is available, pull if not
if ! curl -sf "${OLLAMA_URL}/api/tags" | python3 -c "
import sys, json
tags = json.load(sys.stdin)
models = [m['name'] for m in tags.get('models', [])]
sys.exit(0 if '${MODEL}' in models else 1)
" 2>/dev/null; then
    echo ""
    echo "Pulling model ${MODEL} (this only happens once, ~4.7 GB)..."
    echo "This may take several minutes depending on your internet speed."
    echo ""
    curl -sf "${OLLAMA_URL}/api/pull" -d "{\"name\": \"${MODEL}\"}" | while read -r line; do
        status=$(echo "$line" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status',''))" 2>/dev/null)
        if [ -n "$status" ]; then
            echo "  $status"
        fi
    done
    echo "Model ready."
fi

# Check for PDFs
PDF_COUNT=$(find /app/data/documents -name "*.pdf" 2>/dev/null | wc -l)
if [ "$PDF_COUNT" -eq "0" ]; then
    echo ""
    echo "WARNING: No PDF files found in data/documents/"
    echo "Place your PDFs in the data/documents/ folder and restart."
    echo ""
fi

echo ""
echo "Starting application..."
echo "Open http://localhost:7860 in your browser"
echo ""

exec python -m src.main
