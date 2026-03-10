"""
Main entry point for the Bilingual RAG Q&A System.

Usage:
    python -m src.main                    # Uses default config.yaml
    python -m src.main path/to/config.yaml  # Uses custom config

This script:
1. Loads configuration
2. Extracts and indexes PDFs (if not already done)
3. Initializes retrieval, LLM, and QA components
4. Launches the chat interface
"""

import sys
import uvicorn
from pathlib import Path

from src.config.settings import Settings
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.chunking import IntelligentChunker
from src.ingestion.indexer import EmbeddingIndexer
from src.retrieval.retriever import ThresholdRetriever, HybridRetriever
from src.llm.ollama_client import OllamaClient
from src.chat.qa_chain import RAGQAChain
from src.chat.language_detector import LanguageDetector
from src.chat.citation_verifier import CitationVerifier
from src.ui.api import create_app


def build_index(settings: Settings, indexer: EmbeddingIndexer) -> list:
    """Extract PDFs, chunk them, and build the vector index. Returns all chunks."""
    all_chunks = []

    for lang, pdf_path in settings.pdf_paths.items():
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            print(f"WARNING: PDF not found: {pdf_file} ({lang}) — skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"Processing {lang} document: {pdf_file.name}")
        print(f"{'='*60}")

        # Extract text with metadata
        extractor = PDFExtractor(str(pdf_file))
        documents = extractor.extract_with_metadata(
            language="fa" if lang == "persian" else "en",
            source=lang,
        )

        # Chunk documents
        chunker = IntelligentChunker(
            chunk_size=settings.chunking.chunk_size,
            chunk_overlap=settings.chunking.chunk_overlap,
            min_chunk_size=settings.chunking.min_chunk_size,
        )
        chunks = chunker.chunk_documents(documents)
        all_chunks.extend(chunks)

    if not all_chunks:
        print("\nERROR: No chunks created. Check that your PDFs are in the correct location.")
        print(f"Expected paths: {settings.pdf_paths}")
        sys.exit(1)

    # Index all chunks
    print(f"\n{'='*60}")
    print(f"Indexing {len(all_chunks)} total chunks...")
    print(f"{'='*60}")
    indexer.index_chunks(all_chunks)

    return all_chunks


def load_chunks_from_chroma(indexer: EmbeddingIndexer) -> list:
    """Load all chunks from an existing ChromaDB collection."""
    collection = indexer.get_collection()
    count = collection.count()
    all_chunks = []
    batch_size = 100

    for offset in range(0, count, batch_size):
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        for i in range(len(results["ids"])):
            all_chunks.append({
                "chunk_id": results["ids"][i],
                "text": results["documents"][i],
                "page_num": results["metadatas"][i].get("page_num", 0),
                "section_header": results["metadatas"][i].get("section_header", "General"),
                "language": results["metadatas"][i].get("language", "en"),
                "source": results["metadatas"][i].get("source", "unknown"),
            })

    return all_chunks


def main(config_path: str = "config.yaml"):
    """Build and launch the complete RAG Q&A system."""

    print("=" * 60)
    print("  Bilingual RAG Q&A System")
    print("=" * 60)

    # 1. Load config
    print(f"\nLoading config from: {config_path}")
    settings = Settings.from_yaml(config_path)

    # Validate
    warnings = settings.validate()
    for w in warnings:
        print(f"  WARNING: {w}")

    # Ensure directories exist
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)

    # 2. Initialize embedding model and indexer
    print(f"\nInitializing embedding model: {settings.retrieval.embedding_model}")
    indexer = EmbeddingIndexer(
        embedding_model=settings.retrieval.embedding_model,
        chroma_path=str(settings.chroma_path),
        batch_size=settings.retrieval.batch_size,
    )

    # 3. Build index if needed
    all_chunks = None
    if not indexer.collection_exists():
        print("\nNo existing index found. Building from PDFs...")
        all_chunks = build_index(settings, indexer)
    else:
        count = indexer.collection.count()
        print(f"\nUsing existing index with {count} chunks.")
        print("  (Delete data/chroma_db/ to force re-indexing)")

    # 4. Initialize retriever (hybrid or dense-only based on config)
    if settings.retrieval.hybrid.enabled:
        from src.retrieval.bm25_index import BM25Index

        print(f"\nBuilding BM25 index for hybrid retrieval...")
        bm25_index = BM25Index()

        # Load chunks for BM25 if we didn't just index them
        if all_chunks is None:
            all_chunks = load_chunks_from_chroma(indexer)

        bm25_index.build(all_chunks)

        # Optional cross-encoder reranker
        reranker = None
        if settings.retrieval.reranking.enabled:
            from src.retrieval.reranker import CrossEncoderReranker
            print(f"\nLoading cross-encoder reranker...")
            reranker = CrossEncoderReranker(
                model_name=settings.retrieval.reranking.model
            )

        retriever = HybridRetriever(
            collection=indexer.get_collection(),
            embedding_model=indexer.model,
            bm25_index=bm25_index,
            similarity_threshold=settings.retrieval.similarity_threshold,
            top_k=settings.retrieval.top_k,
            dense_weight=settings.retrieval.hybrid.dense_weight,
            bm25_weight=settings.retrieval.hybrid.bm25_weight,
            reranker=reranker,
        )
        mode = "Hybrid (dense + BM25)"
        if reranker:
            mode += " + cross-encoder reranking"
        print(f"  Retrieval mode: {mode}")
    else:
        retriever = ThresholdRetriever(
            collection=indexer.get_collection(),
            embedding_model=indexer.model,
            similarity_threshold=settings.retrieval.similarity_threshold,
            top_k=settings.retrieval.top_k,
        )
        print(f"  Retrieval mode: Dense only")

    # 5. Initialize Ollama LLM client
    print(f"\nConnecting to Ollama at {settings.llm.base_url}")
    ollama = OllamaClient(
        base_url=settings.llm.base_url,
        model=settings.llm.model,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
    )

    status = ollama.get_status()
    if not status["server_running"]:
        print("\nERROR: Ollama is not running!")
        print("  Start it with: ollama serve")
        print(f"  Expected URL: {settings.llm.base_url}")
        sys.exit(1)

    if not status["model_available"]:
        print(f"\nWARNING: Model '{settings.llm.model}' not found in Ollama.")
        print(f"  Pull it with: ollama pull {settings.llm.model}")
        print("  Continuing anyway (will fail on first query)...")

    print(f"  Model: {settings.llm.model}")
    print(f"  Temperature: {settings.llm.temperature}")

    # 6. Initialize citation verifier (if enabled)
    citation_verifier = None
    if settings.citation_verification.enabled:
        citation_verifier = CitationVerifier()
        print(f"  Citation verification: enabled")

    # 7. Build QA chain
    lang_detector = LanguageDetector()
    qa_chain = RAGQAChain(
        retriever=retriever,
        ollama_client=ollama,
        language_detector=lang_detector,
        citation_verifier=citation_verifier,
    )

    # 8. Launch UI
    print(f"\nLaunching on port {settings.ui.port}...")
    print(f"  Open: http://localhost:{settings.ui.port}")
    print()

    app = create_app(qa_chain)
    uvicorn.run(app, host="0.0.0.0", port=settings.ui.port, log_level="warning")


if __name__ == "__main__":
    config = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config)
