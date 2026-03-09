"""
Embedding and ChromaDB indexing pipeline.
Embeds text chunks using multilingual-e5-large and stores in ChromaDB.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm


class EmbeddingIndexer:
    """Embed text chunks and index them in a persistent ChromaDB collection."""

    COLLECTION_NAME = "rag_documents"

    def __init__(
        self,
        embedding_model: str = "intfloat/multilingual-e5-large",
        chroma_path: str = "./data/chroma_db",
        batch_size: int = 32,
    ):
        self.batch_size = batch_size
        self.chroma_path = Path(chroma_path)
        self.chroma_path.mkdir(parents=True, exist_ok=True)

        # Load embedding model
        print(f"Loading embedding model: {embedding_model}")
        self.model = SentenceTransformer(embedding_model)

        # Initialize persistent ChromaDB
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: List[Dict]) -> int:
        """
        Embed and store chunks in ChromaDB.

        For multilingual-e5-large, we prefix queries with "query: "
        and passages with "passage: " for best results.

        Returns the number of chunks indexed.
        """
        if not chunks:
            print("No chunks to index.")
            return 0

        # Check if already indexed
        existing_count = self.collection.count()
        if existing_count > 0:
            print(f"Collection already has {existing_count} chunks. Clearing and re-indexing...")
            self.client.delete_collection(self.COLLECTION_NAME)
            self.collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

        print(f"Indexing {len(chunks)} chunks...")

        # Process in batches
        for i in tqdm(range(0, len(chunks), self.batch_size), desc="Indexing"):
            batch = chunks[i : i + self.batch_size]

            # Prepare texts with e5 passage prefix
            texts = [f"passage: {chunk['text']}" for chunk in batch]
            ids = [chunk["chunk_id"] for chunk in batch]

            # Embed
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()

            # Prepare metadata (ChromaDB metadata must be flat: str, int, float, bool)
            metadatas = []
            documents = []
            for chunk in batch:
                metadatas.append({
                    "page_num": chunk["page_num"],
                    "section_header": chunk.get("section_header", "General"),
                    "language": chunk.get("language", "unknown"),
                    "source": chunk.get("source", "unknown"),
                })
                documents.append(chunk["text"])

            # Add to ChromaDB
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        total = self.collection.count()
        print(f"Indexed {total} chunks to ChromaDB at {self.chroma_path}")
        return total

    def collection_exists(self) -> bool:
        """Check if the collection already has indexed data."""
        try:
            return self.collection.count() > 0
        except Exception:
            return False

    def get_collection(self):
        """Return the ChromaDB collection for retrieval."""
        return self.collection
