"""
Auto-generate a golden test dataset from indexed chunks.

Reads chunks from ChromaDB, uses the LLM to generate natural questions,
and extracts gold-standard answers directly from the chunk text.

Usage:
    python -m src.evaluation.generate_golden_dataset
    python -m src.evaluation.generate_golden_dataset --config config.yaml
"""

import json
import sys
import random
from pathlib import Path
from typing import List, Dict

from src.config.settings import Settings
from src.ingestion.indexer import EmbeddingIndexer
from src.llm.ollama_client import OllamaClient


# Prompt to generate a question from a chunk
QUESTION_GEN_PROMPT_EN = """Given the following text excerpt from a policy document, generate ONE specific factual question that can be answered using ONLY this text. The question should be natural — the kind a citizen, journalist, or researcher would ask.

TEXT:
{chunk_text}

Rules:
- The question must be answerable entirely from the text above.
- Make it specific, not vague. Bad: "What does the document say?" Good: "What is the proposed timeline for transitional governance?"
- Output ONLY the question, nothing else. No numbering, no explanation."""

QUESTION_GEN_PROMPT_FA = """با توجه به بخش زیر از یک سند سیاسی، یک سوال واقعی و مشخص بنویسید که فقط با استفاده از این متن قابل پاسخ باشد. سوال باید طبیعی باشد.

متن:
{chunk_text}

قوانین:
- سوال باید کاملاً از متن بالا قابل پاسخ باشد.
- مشخص باشد، نه مبهم.
- فقط سوال را بنویسید، بدون توضیح اضافی."""

ANSWER_EXTRACT_PROMPT_EN = """Given this text excerpt and question, extract the answer by quoting DIRECTLY from the text. Include [Page {page}] citation.

TEXT (Page {page}, Section: {section}):
{chunk_text}

QUESTION: {question}

Rules:
- Quote directly from the text. Use quotation marks.
- Include [Page {page}] after each quoted sentence.
- Do NOT add any information not in the text.
- Output ONLY the answer."""

ANSWER_EXTRACT_PROMPT_FA = """با توجه به این متن و سوال، پاسخ را مستقیماً از متن نقل‌قول کنید. ارجاع [صفحه {page}] را اضافه کنید.

متن (صفحه {page}، بخش: {section}):
{chunk_text}

سوال: {question}

قوانین:
- مستقیماً از متن نقل‌قول کنید.
- بعد از هر جمله [صفحه {page}] بنویسید.
- هیچ اطلاعات اضافی اضافه نکنید.
- فقط پاسخ را بنویسید."""


def load_chunks_from_chroma(settings: Settings) -> List[Dict]:
    """Load all chunks from ChromaDB."""
    indexer = EmbeddingIndexer(
        embedding_model=settings.retrieval.embedding_model,
        chroma_path=str(settings.chroma_path),
        batch_size=settings.retrieval.batch_size,
    )

    collection = indexer.get_collection()
    count = collection.count()

    if count == 0:
        print("ERROR: No chunks in ChromaDB. Run the main app first to index PDFs.")
        sys.exit(1)

    print(f"Loading {count} chunks from ChromaDB...")

    # Fetch all chunks in batches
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


def select_diverse_chunks(chunks: List[Dict], target_count: int, language: str) -> List[Dict]:
    """Select diverse chunks covering different pages and sections."""
    lang_chunks = [c for c in chunks if c["language"] == language]

    if not lang_chunks:
        return []

    # Group by section to ensure diversity
    by_section = {}
    for chunk in lang_chunks:
        section = chunk["section_header"]
        if section not in by_section:
            by_section[section] = []
        by_section[section].append(chunk)

    # Pick from each section proportionally
    selected = []
    sections = list(by_section.keys())
    per_section = max(1, target_count // len(sections))

    for section in sections:
        section_chunks = by_section[section]
        # Prefer chunks with more text (more content to ask about)
        section_chunks.sort(key=lambda c: len(c["text"]), reverse=True)
        selected.extend(section_chunks[:per_section])

    # Shuffle and trim to target
    random.shuffle(selected)
    return selected[:target_count]


def generate_qa_pair(
    chunk: Dict, llm: OllamaClient, language: str
) -> Dict:
    """Generate a question-answer pair from a single chunk."""

    # Generate question
    if language == "fa":
        q_prompt = QUESTION_GEN_PROMPT_FA.format(chunk_text=chunk["text"])
    else:
        q_prompt = QUESTION_GEN_PROMPT_EN.format(chunk_text=chunk["text"])

    question = llm.generate(
        "You generate questions from document excerpts. Output only the question.",
        q_prompt,
    ).strip().strip('"').strip("'")

    if not question or question.startswith("Error:"):
        return None

    # Generate gold answer (extractive)
    if language == "fa":
        a_prompt = ANSWER_EXTRACT_PROMPT_FA.format(
            chunk_text=chunk["text"],
            question=question,
            page=chunk["page_num"],
            section=chunk["section_header"],
        )
    else:
        a_prompt = ANSWER_EXTRACT_PROMPT_EN.format(
            chunk_text=chunk["text"],
            question=question,
            page=chunk["page_num"],
            section=chunk["section_header"],
        )

    gold_answer = llm.generate(
        "You extract answers from document excerpts. Quote directly with citations.",
        a_prompt,
    ).strip()

    if not gold_answer or gold_answer.startswith("Error:"):
        return None

    return {
        "question": question,
        "gold_answer": gold_answer,
        "source_pages": [chunk["page_num"]],
        "source_sections": [chunk["section_header"]],
        "source_chunk_ids": [chunk["chunk_id"]],
        "language": language,
    }


def generate_golden_dataset(config_path: str = "config.yaml"):
    """Main function to generate the golden test dataset."""

    print("=" * 60)
    print("  Golden Dataset Generator")
    print("=" * 60)

    settings = Settings.from_yaml(config_path)
    target_pairs = settings.evaluation.num_qa_pairs

    # Load chunks
    chunks = load_chunks_from_chroma(settings)
    en_chunks = [c for c in chunks if c["language"] == "en"]
    fa_chunks = [c for c in chunks if c["language"] == "fa"]
    print(f"  English chunks: {len(en_chunks)}")
    print(f"  Persian chunks: {len(fa_chunks)}")

    # Distribute pairs: ~60% EN, ~40% FA (proportional to doc sizes)
    en_target = int(target_pairs * 0.6)
    fa_target = target_pairs - en_target

    en_selected = select_diverse_chunks(chunks, en_target, "en")
    fa_selected = select_diverse_chunks(chunks, fa_target, "fa")
    print(f"\n  Generating {len(en_selected)} EN + {len(fa_selected)} FA Q&A pairs...")

    # Initialize LLM
    llm = OllamaClient(
        base_url=settings.llm.base_url,
        model=settings.llm.model,
        temperature=0.3,  # Slightly higher for question diversity
        max_tokens=512,
    )

    status = llm.get_status()
    if not status["server_running"]:
        print("ERROR: Ollama is not running. Start with: ollama serve")
        sys.exit(1)

    # Generate pairs
    dataset = []
    counter = 0

    for lang_label, selected in [("en", en_selected), ("fa", fa_selected)]:
        print(f"\n  Processing {lang_label.upper()} chunks...")
        for i, chunk in enumerate(selected):
            pair = generate_qa_pair(chunk, llm, lang_label)
            if pair:
                counter += 1
                pair["id"] = f"{lang_label}_qa_{counter:03d}"
                dataset.append(pair)
                print(f"    [{counter}/{len(en_selected) + len(fa_selected)}] "
                      f"Page {chunk['page_num']}: {pair['question'][:60]}...")
            else:
                print(f"    [SKIP] Failed to generate for page {chunk['page_num']}")

    # Save
    output_path = Path(settings.evaluation.golden_dataset_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            "total_pairs": len(dataset),
            "en_pairs": sum(1 for p in dataset if p["language"] == "en"),
            "fa_pairs": sum(1 for p in dataset if p["language"] == "fa"),
            "model_used": settings.llm.model,
        },
        "pairs": dataset,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  Generated {len(dataset)} Q&A pairs")
    print(f"    EN: {output['metadata']['en_pairs']}")
    print(f"    FA: {output['metadata']['fa_pairs']}")
    print(f"  Saved to: {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    config = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    generate_golden_dataset(config)
