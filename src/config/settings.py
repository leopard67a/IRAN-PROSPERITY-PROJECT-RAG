"""
Configuration management for the RAG Q&A system.
Loads settings from config.yaml and provides typed access.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ChunkingConfig:
    chunk_size: int = 512
    chunk_overlap: int = 100
    min_chunk_size: int = 50


@dataclass
class RetrievalConfig:
    similarity_threshold: float = 0.35
    top_k: int = 5
    embedding_model: str = "intfloat/multilingual-e5-large"
    batch_size: int = 32


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:14b-instruct"
    temperature: float = 0.1
    max_tokens: int = 1024


@dataclass
class UIConfig:
    port: int = 7860
    share: bool = False
    title: str = "Document Q&A | پرسش و پاسخ از سند"


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    chroma_path: Path = field(default_factory=lambda: Path("./data/chroma_db"))
    pdf_paths: Dict[str, str] = field(default_factory=dict)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "Settings":
        """Load settings from a YAML configuration file."""
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"Warning: {config_path} not found, using defaults.")
            return cls()

        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        return cls(
            data_dir=Path(cfg.get("data_dir", "./data")),
            chroma_path=Path(cfg.get("chroma_path", "./data/chroma_db")),
            pdf_paths=cfg.get("pdf_paths", {}),
            chunking=ChunkingConfig(**cfg.get("chunking", {})),
            retrieval=RetrievalConfig(**cfg.get("retrieval", {})),
            llm=LLMConfig(**cfg.get("llm", {})),
            ui=UIConfig(**cfg.get("ui", {})),
        )

    def validate(self) -> list:
        """Check for common configuration issues. Returns list of warnings."""
        warnings = []
        for lang, path in self.pdf_paths.items():
            if not Path(path).exists():
                warnings.append(f"PDF not found: {path} ({lang})")
        if self.retrieval.similarity_threshold < 0.1:
            warnings.append("Similarity threshold very low — may retrieve irrelevant chunks.")
        if self.retrieval.similarity_threshold > 0.8:
            warnings.append("Similarity threshold very high — may reject relevant chunks.")
        return warnings
