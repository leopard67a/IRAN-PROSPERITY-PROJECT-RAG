"""
Evaluation runner for the RAG Q&A system.

Runs the full QA pipeline against a golden dataset and measures:
1. Faithfulness — does the answer only use retrieved context?
2. Answer Relevance — does the answer address the question?
3. Retrieval Precision — are retrieved chunks actually relevant?
4. Citation Accuracy — do cited pages match retrieved chunks?

Usage:
    python -m src.evaluation.evaluator
    python -m src.evaluation.evaluator --output data/eval_results.json
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import List, Dict, Optional

from src.config.settings import Settings
from src.chat.qa_chain import RAGQAChain


class RAGEvaluator:
    """Evaluate RAG pipeline quality against a golden dataset."""

    def __init__(self, qa_chain: RAGQAChain, golden_dataset_path: str):
        self.qa_chain = qa_chain
        self.dataset = self._load_dataset(golden_dataset_path)

    def _load_dataset(self, path: str) -> List[Dict]:
        """Load golden dataset from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("pairs", [])

    def evaluate_all(self, verbose: bool = True) -> Dict:
        """Run evaluation on entire golden dataset."""
        results = {
            "total_samples": len(self.dataset),
            "per_sample": [],
            "metrics": {
                "faithfulness": [],
                "answer_relevance": [],
                "retrieval_precision": [],
                "citation_accuracy": [],
            },
            "by_language": {"en": [], "fa": []},
        }

        for i, sample in enumerate(self.dataset):
            if verbose:
                lang = sample["language"].upper()
                print(f"  [{i+1}/{len(self.dataset)}] ({lang}) {sample['question'][:60]}...")

            start_time = time.time()
            result = self._evaluate_single(sample)
            result["latency_seconds"] = round(time.time() - start_time, 2)

            results["per_sample"].append(result)
            results["by_language"][sample["language"]].append(result)

            for metric in results["metrics"]:
                if result[metric] is not None:
                    results["metrics"][metric].append(result[metric])

        # Compute aggregates
        results["summary"] = self._compute_summary(results)
        return results

    def _evaluate_single(self, sample: Dict) -> Dict:
        """Evaluate a single Q&A pair."""
        question = sample["question"]
        gold_pages = set(sample.get("source_pages", []))
        language = sample["language"]

        # Run the QA pipeline
        response = self.qa_chain.answer(question)

        answer = response["answer"]
        retrieved_chunks = response.get("retrieved_chunks", [])
        has_answer = response["has_answer"]

        # Metric 1: Faithfulness
        # Check if every sentence in the answer appears to come from context
        faithfulness = self._score_faithfulness(answer, retrieved_chunks, has_answer)

        # Metric 2: Answer Relevance
        # Simple heuristic: does the answer contain content related to the question?
        relevance = self._score_answer_relevance(question, answer, has_answer)

        # Metric 3: Retrieval Precision
        # What fraction of retrieved chunk pages overlap with gold source pages?
        retrieval_precision = self._score_retrieval_precision(retrieved_chunks, gold_pages)

        # Metric 4: Citation Accuracy
        # Do [Page X] citations in the answer match pages from retrieved chunks?
        citation_accuracy = self._score_citation_accuracy(answer, retrieved_chunks, language)

        return {
            "id": sample.get("id", ""),
            "language": language,
            "question": question,
            "system_answer": answer,
            "gold_answer": sample.get("gold_answer", ""),
            "has_answer": has_answer,
            "num_chunks_retrieved": len(retrieved_chunks),
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "retrieval_precision": retrieval_precision,
            "citation_accuracy": citation_accuracy,
        }

    def _score_faithfulness(
        self, answer: str, chunks: List[Dict], has_answer: bool
    ) -> float:
        """
        Score faithfulness: does the answer only use content from retrieved chunks?

        Heuristic approach (no LLM-as-judge to keep it fast):
        - Extract sentences from the answer
        - For each sentence, check if key words appear in any chunk
        - Score = fraction of sentences with chunk overlap
        """
        if not has_answer:
            # Short-circuit answers are perfectly faithful
            return 1.0

        if not chunks:
            return 0.0

        # Combine all chunk text
        context = " ".join(c["text"].lower() for c in chunks)

        # Extract answer sentences (split on period, exclamation, question mark)
        sentences = re.split(r'[.!?؟]\s+', answer)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        if not sentences:
            return 1.0

        supported = 0
        for sentence in sentences:
            # Remove citations for comparison
            clean = re.sub(r'\[(?:Page|صفحه)\s*\d+[^\]]*\]', '', sentence).strip().lower()
            # Check if meaningful words from the sentence appear in context
            words = [w for w in clean.split() if len(w) > 3]
            if not words:
                supported += 1
                continue
            overlap = sum(1 for w in words if w in context)
            # If >40% of significant words found in context, consider it supported
            if overlap / len(words) >= 0.4:
                supported += 1

        return round(supported / len(sentences), 4)

    def _score_answer_relevance(
        self, question: str, answer: str, has_answer: bool
    ) -> float:
        """
        Score answer relevance: does the answer address the question?

        Heuristic: keyword overlap between question and answer.
        """
        if not has_answer:
            # "Not discussed" is a valid, relevant answer if no content exists
            return 1.0

        q_words = set(w.lower() for w in question.split() if len(w) > 3)
        a_words = set(w.lower() for w in answer.split() if len(w) > 3)

        if not q_words:
            return 1.0

        overlap = len(q_words & a_words)
        # At least some question keywords should appear in answer
        score = min(1.0, overlap / max(1, len(q_words) * 0.3))
        return round(score, 4)

    def _score_retrieval_precision(
        self, chunks: List[Dict], gold_pages: set
    ) -> Optional[float]:
        """
        Score retrieval precision: do retrieved chunks come from the right pages?

        Score = fraction of retrieved chunks whose page_num is in gold_pages.
        """
        if not chunks:
            return 0.0

        if not gold_pages:
            # No gold pages to compare against
            return None

        correct = sum(1 for c in chunks if c.get("page_num") in gold_pages)
        return round(correct / len(chunks), 4)

    def _score_citation_accuracy(
        self, answer: str, chunks: List[Dict], language: str
    ) -> float:
        """
        Score citation accuracy: do [Page X] citations match retrieved chunk pages?

        This is a deterministic check — no LLM needed.
        """
        # Extract cited pages from answer
        en_pages = [int(p) for p in re.findall(r'\[Page (\d+)', answer)]
        fa_pages = [int(p) for p in re.findall(r'\[صفحه (\d+)', answer)]
        cited_pages = set(en_pages + fa_pages)

        if not cited_pages:
            # No citations found — this itself is a problem, but not a hallucination
            return 1.0 if not chunks else 0.0

        # Pages present in retrieved chunks
        retrieved_pages = set(c.get("page_num") for c in chunks)

        # What fraction of cited pages are actually in the retrieved context?
        verified = sum(1 for p in cited_pages if p in retrieved_pages)
        return round(verified / len(cited_pages), 4)

    def _compute_summary(self, results: Dict) -> Dict:
        """Compute aggregate statistics."""
        metrics = results["metrics"]

        def avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        summary = {
            "overall": {
                "faithfulness": avg(metrics["faithfulness"]),
                "answer_relevance": avg(metrics["answer_relevance"]),
                "retrieval_precision": avg([x for x in metrics["retrieval_precision"] if x is not None]),
                "citation_accuracy": avg(metrics["citation_accuracy"]),
            },
            "by_language": {},
            "latency": {
                "mean_seconds": avg([s["latency_seconds"] for s in results["per_sample"]]),
                "max_seconds": max((s["latency_seconds"] for s in results["per_sample"]), default=0),
            },
        }

        # Per-language breakdown
        for lang in ["en", "fa"]:
            lang_samples = results["by_language"].get(lang, [])
            if lang_samples:
                summary["by_language"][lang] = {
                    "count": len(lang_samples),
                    "faithfulness": avg([s["faithfulness"] for s in lang_samples]),
                    "answer_relevance": avg([s["answer_relevance"] for s in lang_samples]),
                    "retrieval_precision": avg([s["retrieval_precision"] for s in lang_samples if s["retrieval_precision"] is not None]),
                    "citation_accuracy": avg([s["citation_accuracy"] for s in lang_samples]),
                    "mean_latency": avg([s["latency_seconds"] for s in lang_samples]),
                }

        return summary

    def print_report(self, results: Dict):
        """Print a human-readable evaluation report."""
        s = results["summary"]
        overall = s["overall"]

        print("\n" + "=" * 60)
        print("  EVALUATION REPORT")
        print("=" * 60)
        print(f"\n  Total samples: {results['total_samples']}")
        print(f"  Mean latency:  {s['latency']['mean_seconds']}s")
        print(f"  Max latency:   {s['latency']['max_seconds']}s")
        print(f"\n  {'Metric':<25} {'Score':>8}")
        print(f"  {'-'*25} {'-'*8}")
        print(f"  {'Faithfulness':<25} {overall['faithfulness']:>8.1%}")
        print(f"  {'Answer Relevance':<25} {overall['answer_relevance']:>8.1%}")
        print(f"  {'Retrieval Precision':<25} {overall['retrieval_precision']:>8.1%}")
        print(f"  {'Citation Accuracy':<25} {overall['citation_accuracy']:>8.1%}")

        for lang, label in [("en", "English"), ("fa", "Persian")]:
            lang_data = s["by_language"].get(lang)
            if lang_data:
                print(f"\n  --- {label} ({lang_data['count']} samples) ---")
                print(f"  {'Faithfulness':<25} {lang_data['faithfulness']:>8.1%}")
                print(f"  {'Answer Relevance':<25} {lang_data['answer_relevance']:>8.1%}")
                print(f"  {'Retrieval Precision':<25} {lang_data['retrieval_precision']:>8.1%}")
                print(f"  {'Citation Accuracy':<25} {lang_data['citation_accuracy']:>8.1%}")
                print(f"  {'Mean Latency':<25} {lang_data['mean_latency']:>7.1f}s")

        # Flag worst performers
        worst = sorted(results["per_sample"], key=lambda x: x.get("faithfulness", 1))[:3]
        if worst and worst[0]["faithfulness"] < 0.8:
            print(f"\n  ⚠️  Lowest faithfulness samples:")
            for w in worst:
                if w["faithfulness"] < 0.8:
                    print(f"    - [{w['id']}] {w['faithfulness']:.0%}: {w['question'][:50]}...")

        print("\n" + "=" * 60)


def run_evaluation(config_path: str = "config.yaml", output_path: str = None):
    """Main evaluation entry point."""
    from src.ingestion.indexer import EmbeddingIndexer
    from src.retrieval.retriever import ThresholdRetriever
    from src.llm.ollama_client import OllamaClient
    from src.chat.language_detector import LanguageDetector

    print("=" * 60)
    print("  RAG System Evaluation")
    print("=" * 60)

    settings = Settings.from_yaml(config_path)

    # Check golden dataset exists
    golden_path = Path(settings.evaluation.golden_dataset_path)
    if not golden_path.exists():
        print(f"\nERROR: Golden dataset not found at {golden_path}")
        print("  Run first: python -m src.evaluation.generate_golden_dataset")
        sys.exit(1)

    # Initialize pipeline (same as main.py but minimal)
    print("\nInitializing pipeline...")
    indexer = EmbeddingIndexer(
        embedding_model=settings.retrieval.embedding_model,
        chroma_path=str(settings.chroma_path),
        batch_size=settings.retrieval.batch_size,
    )

    if not indexer.collection_exists():
        print("ERROR: No index found. Run the main app first.")
        sys.exit(1)

    # Use the same retriever type as the main app would
    # Import here to handle hybrid retriever if available
    try:
        from src.retrieval.bm25_index import BM25Index
        from src.retrieval.reranker import CrossEncoderReranker

        if settings.retrieval.hybrid.enabled:
            # Build BM25 from existing chunks
            bm25_index = BM25Index()
            collection = indexer.get_collection()
            count = collection.count()
            all_chunks = []
            for offset in range(0, count, 100):
                results = collection.get(limit=100, offset=offset, include=["documents", "metadatas"])
                for i in range(len(results["ids"])):
                    all_chunks.append({
                        "chunk_id": results["ids"][i],
                        "text": results["documents"][i],
                        "language": results["metadatas"][i].get("language", "en"),
                    })
            bm25_index.build(all_chunks)

            reranker = None
            if settings.retrieval.reranking.enabled:
                reranker = CrossEncoderReranker(model_name=settings.retrieval.reranking.model)

            from src.retrieval.retriever import HybridRetriever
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
            print("  Using: HybridRetriever" + (" + CrossEncoder reranking" if reranker else ""))
        else:
            retriever = ThresholdRetriever(
                collection=indexer.get_collection(),
                embedding_model=indexer.model,
                similarity_threshold=settings.retrieval.similarity_threshold,
                top_k=settings.retrieval.top_k,
            )
            print("  Using: ThresholdRetriever (dense only)")
    except ImportError:
        retriever = ThresholdRetriever(
            collection=indexer.get_collection(),
            embedding_model=indexer.model,
            similarity_threshold=settings.retrieval.similarity_threshold,
            top_k=settings.retrieval.top_k,
        )
        print("  Using: ThresholdRetriever (dense only)")

    ollama = OllamaClient(
        base_url=settings.llm.base_url,
        model=settings.llm.model,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
    )

    qa_chain = RAGQAChain(
        retriever=retriever,
        ollama_client=ollama,
        language_detector=LanguageDetector(),
    )

    # Run evaluation
    evaluator = RAGEvaluator(qa_chain, str(golden_path))

    print(f"\nRunning evaluation on {len(evaluator.dataset)} samples...\n")
    results = evaluator.evaluate_all(verbose=True)

    # Print report
    evaluator.print_report(results)

    # Save results
    if output_path is None:
        output_path = "data/evaluation_results.json"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to: {out}")


if __name__ == "__main__":
    config = "config.yaml"
    output = None
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--config" and i + 1 < len(args):
            config = args[i + 1]
        elif arg == "--output" and i + 1 < len(args):
            output = args[i + 1]
    run_evaluation(config, output)
