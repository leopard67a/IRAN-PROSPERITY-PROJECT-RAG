"""
Configuration management for the RAG Q&A system.
Loads settings from config.yaml and provides typed access.
"""

import os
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
class HybridConfig:
    enabled: bool = True
    dense_weight: float = 0.6
    bm25_weight: float = 0.4


@dataclass
class RerankingConfig:
    enabled: bool = True
    model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@dataclass
class RetrievalConfig:
    similarity_threshold: float = 0.35
    top_k: int = 5
    embedding_model: str = "intfloat/multilingual-e5-large"
    batch_size: int = 32
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    reranking: RerankingConfig = field(default_factory=RerankingConfig)


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:7b-instruct"
    temperature: float = 0.1
    max_tokens: int = 1024


@dataclass
class UIConfig:
    port: int = 7860
    share: bool = False
    title: str = "Document Q&A | پرسش و پاسخ از سند"


@dataclass
class CitationVerificationConfig:
    enabled: bool = True


@dataclass
class EvaluationConfig:
    golden_dataset_path: str = "./data/golden_dataset.json"
    num_qa_pairs: int = 80


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    chroma_path: Path = field(default_factory=lambda: Path("./data/chroma_db"))
    pdf_paths: Dict[str, str] = field(default_factory=dict)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    citation_verification: CitationVerificationConfig = field(default_factory=CitationVerificationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "Settings":
        """Load settings from a YAML configuration file."""
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"Warning: {config_path} not found, using defaults.")
            return cls()

        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        # Parse nested retrieval config
        retrieval_cfg = cfg.get("retrieval", {})
        hybrid_cfg = retrieval_cfg.pop("hybrid", {})
        reranking_cfg = retrieval_cfg.pop("reranking", {})

        retrieval = RetrievalConfig(
            **retrieval_cfg,
            hybrid=HybridConfig(**hybrid_cfg) if hybrid_cfg else HybridConfig(),
            reranking=RerankingConfig(**reranking_cfg) if reranking_cfg else RerankingConfig(),
        )

        settings = cls(
            data_dir=Path(cfg.get("data_dir", "./data")),
            chroma_path=Path(cfg.get("chroma_path", "./data/chroma_db")),
            pdf_paths=cfg.get("pdf_paths", {}),
            chunking=ChunkingConfig(**cfg.get("chunking", {})),
            retrieval=retrieval,
            llm=LLMConfig(**cfg.get("llm", {})),
            ui=UIConfig(**cfg.get("ui", {})),
            citation_verification=CitationVerificationConfig(**cfg.get("citation_verification", {})),
            evaluation=EvaluationConfig(**cfg.get("evaluation", {})),
        )

        # Environment variable overrides (used by Docker)
        if os.environ.get("OLLAMA_BASE_URL"):
            settings.llm.base_url = os.environ["OLLAMA_BASE_URL"]

        return settings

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
        if self.retrieval.hybrid.enabled:
            w_sum = self.retrieval.hybrid.dense_weight + self.retrieval.hybrid.bm25_weight
            if abs(w_sum - 1.0) > 0.01:
                warnings.append(f"Hybrid weights sum to {w_sum}, should be 1.0")
        return warnings
