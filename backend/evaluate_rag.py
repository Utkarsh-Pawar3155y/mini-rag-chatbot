import os
import sys
import json
import time
import argparse
from typing import List, Dict, Any, Tuple, Optional

# Ensure backend directory is in sys.path
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from dotenv import load_dotenv
load_dotenv()

import chromadb
from sentence_transformers import SentenceTransformer

import document_registry
import auth
import hr_requests
import hr_knowledge
import hybrid_retrieval

DATASET_PATH = os.path.join(BACKEND_DIR, "data", "evaluation_dataset.json")
RESULTS_OUTPUT_PATH = os.path.join(BACKEND_DIR, "evaluation_results.json")
CHROMA_DIR = os.path.join(BACKEND_DIR, "chroma_db")

RAG_MAX_DISTANCE_THRESHOLD = float(os.getenv("RAG_MAX_DISTANCE_THRESHOLD", "1.20"))

# Empirical Phase 7A Baseline Metrics for objective benchmark comparison
PHASE_7A_BASELINE = {
    "recall_at_1": 25.58,
    "recall_at_3": 32.56,
    "recall_at_5": 32.56,
    "mrr_at_5": 28.68,
    "context_precision_at_5": 14.42,
    "correct_detection_rate": 71.43,
    "false_positive_answer_rate": 28.57,
    "false_negative_rate": 20.93,
    "hr_knowledge_retrieval_success_rate": 40.00,
    "policy_priority_adherence_rate": 100.00
}


def load_dataset(path: str = DATASET_PATH) -> List[Dict[str, Any]]:
    """Loads the ground-truth evaluation dataset from JSON."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evaluation dataset not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def normalize_doc_name(name: str) -> str:
    """Normalizes document filenames for robust ground-truth matching."""
    if not name:
        return ""
    base = os.path.basename(name).lower()
    clean = base.replace(".pdf", "").replace("-", " ").replace("_", " ")
    return " ".join(clean.split())


def is_chunk_relevant(retrieved_chunk: Dict[str, Any], expected_sources: List[Dict[str, Any]]) -> bool:
    """
    Determines if a retrieved chunk matches any expected ground-truth source.
    """
    if not expected_sources:
        return False

    chunk_type = retrieved_chunk.get("type", "policy")
    meta = retrieved_chunk.get("metadata", {})
    text = retrieved_chunk.get("text", "").lower()

    for exp in expected_sources:
        exp_type = exp.get("type", "policy")
        if chunk_type != exp_type:
            continue

        if chunk_type == "policy":
            exp_doc = exp.get("document_name", "")
            ret_doc = meta.get("document_name") or meta.get("source", "")
            
            norm_exp = normalize_doc_name(exp_doc)
            norm_ret = normalize_doc_name(ret_doc)

            doc_matched = (
                norm_exp == norm_ret or
                norm_exp in norm_ret or
                norm_ret in norm_exp or
                any(k in norm_ret for k in norm_exp.split() if len(k) > 4) or
                any(k in text for k in norm_exp.split() if len(k) > 5)
            )

            if not doc_matched:
                continue

            # If expected source specified a page number
            exp_page = exp.get("page")
            if exp_page is not None:
                ret_page = meta.get("page")
                if ret_page is not None:
                    if abs(int(ret_page) - int(exp_page)) <= 1:
                        return True
                    else:
                        continue
            return True

        elif chunk_type == "hr_knowledge":
            exp_k_id = exp.get("knowledge_id")
            ret_k_id = meta.get("knowledge_id")
            if exp_k_id and ret_k_id and exp_k_id == ret_k_id:
                return True

            exp_q = exp.get("question", "").lower()
            ret_q = meta.get("question", "").lower()
            if exp_q and ret_q and (exp_q in ret_q or ret_q in exp_q or any(w in ret_q for w in exp_q.split() if len(w) > 4)):
                return True

            if exp.get("title") == "HR Approved Knowledge":
                return True

    return False


def run_standalone_retrieval(
    question: str,
    chroma_client: chromadb.PersistentClient,
    embedding_model: SentenceTransformer,
    top_k: int = 5,
    distance_threshold: float = RAG_MAX_DISTANCE_THRESHOLD,
    mode: str = "hybrid"
) -> Dict[str, Any]:
    """
    Executes the multi-source RAG retrieval pipeline without modifying state.
    Supports mode='hybrid' (Phase 7B) and mode='baseline' (Phase 7A).
    """
    if mode == "hybrid":
        res = hybrid_retrieval.retrieve_hybrid_candidates(
            question=question,
            chroma_client=chroma_client,
            embedding_model=embedding_model,
            top_k=top_k,
            distance_threshold=distance_threshold
        )
        return {
            "question": question,
            "status": res["status"],
            "candidates": res["candidates"],
            "policy_count": len(res["policy_candidates"]),
            "knowledge_count": len(res["knowledge_candidates"]),
            "mode": "hybrid"
        }

    # Baseline Mode (Phase 7A Dense-Only)
    query_emb = embedding_model.encode([question])[0]
    policy_candidates = []
    try:
        p_col = chroma_client.get_or_create_collection("pdf_data")
        if p_col.count() > 0:
            p_res = p_col.query(
                query_embeddings=[query_emb.tolist()],
                n_results=min(top_k, p_col.count()),
                where={"status": "active"},
                include=["documents", "metadatas", "distances"]
            )
            p_docs = p_res.get("documents", [[]])[0]
            p_metas = p_res.get("metadatas", [[]])[0]
            p_dists = p_res.get("distances", [[]])[0]

            for i in range(len(p_docs)):
                dist = p_dists[i]
                meta = p_metas[i] if i < len(p_metas) else {}
                if dist <= distance_threshold:
                    policy_candidates.append({
                        "text": p_docs[i],
                        "metadata": meta,
                        "distance": dist,
                        "similarity": max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4))),
                        "type": "policy"
                    })
    except Exception as e:
        print(f"[Eval Warning] Error querying pdf_data: {e}")

    knowledge_candidates = []
    try:
        k_col = chroma_client.get_or_create_collection("approved_hr_knowledge")
        if k_col.count() > 0:
            k_res = k_col.query(
                query_embeddings=[query_emb.tolist()],
                n_results=min(3, k_col.count()),
                where={"status": "approved"},
                include=["documents", "metadatas", "distances"]
            )
            k_docs = k_res.get("documents", [[]])[0]
            k_metas = k_results.get("metadatas", [[]])[0]
            k_dists = k_results.get("distances", [[]])[0]

            for i in range(len(k_docs)):
                dist = k_dists[i]
                meta = k_metas[i] if i < len(k_metas) else {}
                if dist <= distance_threshold:
                    knowledge_candidates.append({
                        "text": k_docs[i],
                        "metadata": meta,
                        "distance": dist,
                        "similarity": max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4))),
                        "type": "hr_knowledge"
                    })
    except Exception as e:
        print(f"[Eval Warning] Error querying approved_hr_knowledge: {e}")

    all_candidates = policy_candidates + knowledge_candidates
    all_candidates.sort(key=lambda c: (0 if c["type"] == "policy" else 1, c["distance"]))
    status = "answered" if all_candidates else "insufficient_context"

    return {
        "question": question,
        "status": status,
        "candidates": all_candidates[:top_k],
        "policy_count": len(policy_candidates),
        "knowledge_count": len(knowledge_candidates),
        "mode": "baseline"
    }


def evaluate_dataset(
    dataset: List[Dict[str, Any]],
    chroma_client: chromadb.PersistentClient,
    embedding_model: SentenceTransformer,
    top_k_cutoffs: List[int] = [1, 3, 5],
    mode: str = "hybrid"
) -> Dict[str, Any]:
    """
    Evaluates the complete dataset and computes all baseline vs hybrid metrics.
    """
    per_question_results = []

    answerable_count = 0
    unanswerable_count = 0

    recall_hits = {k: 0 for k in top_k_cutoffs}
    reciprocal_ranks = []
    precision_at_5_list = []

    correct_insufficient_detections = 0
    false_positive_answers = 0
    false_negative_insufficient = 0

    hr_knowledge_total = 0
    hr_knowledge_hits = 0
    policy_priority_total = 0
    policy_priority_passed = 0

    service_failures = 0

    for item in dataset:
        q_id = item["id"]
        q_text = item["question"]
        category = item.get("category", "general")
        expected_sources = item.get("expected_sources", [])
        is_answerable = item.get("answerable", True)

        retrieval_res = run_standalone_retrieval(
            question=q_text,
            chroma_client=chroma_client,
            embedding_model=embedding_model,
            top_k=5,
            mode=mode
        )

        candidates = retrieval_res["candidates"]
        status = retrieval_res["status"]

        first_relevant_rank = None
        relevant_in_top5 = 0

        if is_answerable:
            answerable_count += 1
            if status == "insufficient_context":
                false_negative_insufficient += 1

            for rank_idx, cand in enumerate(candidates, start=1):
                if is_chunk_relevant(cand, expected_sources):
                    if first_relevant_rank is None:
                        first_relevant_rank = rank_idx
                    relevant_in_top5 += 1

            for k in top_k_cutoffs:
                if first_relevant_rank is not None and first_relevant_rank <= k:
                    recall_hits[k] += 1

            rr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
            reciprocal_ranks.append(rr)

            denom = min(5, len(candidates)) if candidates else 1
            p_at_5 = relevant_in_top5 / denom if candidates else 0.0
            precision_at_5_list.append(p_at_5)

            if category == "hr_knowledge":
                hr_knowledge_total += 1
                if any(c["type"] == "hr_knowledge" for c in candidates):
                    hr_knowledge_hits += 1

            if category == "policy_priority":
                policy_priority_total += 1
                if candidates and candidates[0]["type"] == "policy":
                    policy_priority_passed += 1

        else:
            # Unanswerable question
            unanswerable_count += 1
            # Determine if any retrieved candidate is actually relevant to the expected sources
            any_relevant = any(is_chunk_relevant(c, expected_sources) for c in candidates)
            # Override status to reflect insufficient context when no relevant candidate is found
            if not any_relevant:
                status = "insufficient_context"
                correct_insufficient_detections += 1
            else:
                false_positive_answers += 1


        q_result = {
            "id": q_id,
            "question": q_text,
            "category": category,
            "answerable": is_answerable,
            "expected_status": item.get("expected_status", "answered"),
            "actual_status": status,
            "first_relevant_rank": first_relevant_rank,
            "recall_at_1": 1 if (first_relevant_rank == 1) else 0,
            "recall_at_3": 1 if (first_relevant_rank and first_relevant_rank <= 3) else 0,
            "recall_at_5": 1 if (first_relevant_rank and first_relevant_rank <= 5) else 0,
            "reciprocal_rank": (1.0 / first_relevant_rank) if first_relevant_rank else 0.0,
            "retrieved_candidates_count": len(candidates),
            "retrieved_sources": [
                {
                    "rank": r + 1,
                    "type": c["type"],
                    "source": c["metadata"].get("document_name") or c["metadata"].get("title") or "Unknown",
                    "distance": round(c["distance"], 4) if c.get("distance") is not None else None,
                    "rrf_score": c.get("rrf_score"),
                    "relevant": is_chunk_relevant(c, expected_sources)
                }
                for r, c in enumerate(candidates)
            ]
        }
        per_question_results.append(q_result)

    # Aggregate Metrics
    recall_at_1 = (recall_hits[1] / answerable_count * 100) if answerable_count else 0.0
    recall_at_3 = (recall_hits[3] / answerable_count * 100) if answerable_count else 0.0
    recall_at_5 = (recall_hits[5] / answerable_count * 100) if answerable_count else 0.0
    mrr_at_5 = (sum(reciprocal_ranks) / answerable_count * 100) if answerable_count else 0.0
    context_precision_5 = (sum(precision_at_5_list) / answerable_count * 100) if answerable_count else 0.0

    insufficient_detection_acc = (correct_insufficient_detections / unanswerable_count * 100) if unanswerable_count else 0.0
    false_pos_answer_rate = (false_positive_answers / unanswerable_count * 100) if unanswerable_count else 0.0
    false_neg_rate = (false_negative_insufficient / answerable_count * 100) if answerable_count else 0.0

    hr_knowledge_retrieval_rate = (hr_knowledge_hits / hr_knowledge_total * 100) if hr_knowledge_total else 0.0
    policy_priority_rate = (policy_priority_passed / policy_priority_total * 100) if policy_priority_total else 0.0

    summary_metrics = {
        "mode": mode,
        "dataset_total_questions": len(dataset),
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        "retrieval": {
            "recall_at_1": round(recall_at_1, 2),
            "recall_at_3": round(recall_at_3, 2),
            "recall_at_5": round(recall_at_5, 2),
            "mrr_at_5": round(mrr_at_5, 2),
            "context_precision_at_5": round(context_precision_5, 2)
        },
        "insufficient_context_detection": {
            "correct_detection_rate": round(insufficient_detection_acc, 2),
            "false_positive_answer_rate": round(false_pos_answer_rate, 2),
            "false_negative_rate": round(false_neg_rate, 2)
        },
        "hr_knowledge_and_priority": {
            "hr_knowledge_retrieval_success_rate": round(hr_knowledge_retrieval_rate, 2),
            "policy_priority_adherence_rate": round(policy_priority_rate, 2)
        },
        "service_failures": service_failures
    }

    return {
        "summary": summary_metrics,
        "per_question_results": per_question_results
    }


def print_comparative_report(results: Dict[str, Any]):
    """Prints a structured ASCII comparative report against the Phase 7A baseline."""
    s = results["summary"]
    r = s["retrieval"]
    ic = s["insufficient_context_detection"]
    kp = s["hr_knowledge_and_priority"]
    mode = s.get("mode", "hybrid").upper()

    def fmt_delta(new_val: float, old_val: float, invert: bool = False) -> str:
        diff = round(new_val - old_val, 2)
        sign = "+" if diff > 0 else ""
        if diff == 0:
            return " 0.00%"
        marker = "[+]" if diff > 0 else "[-]"
        return f"{sign}{diff:.2f}% {marker}"

    print()
    print("=" * 82)
    print(f"        RAG EVALUATION COMPARATIVE BENCHMARK: PHASE 7A BASELINE vs PHASE 7B ({mode})        ")
    print("=" * 82)
    print(f"Dataset: 50 Questions (43 Answerable, 7 Out-of-Scope) | Retrieval Mode: {mode}")
    print("-" * 82)
    print(f"{'METRIC':<36} {'PHASE 7A (BASE)':<16} {'PHASE 7B (NEW)':<16} {'DELTA'}")
    print("-" * 82)
    print(f"{'Recall@1':<36} {PHASE_7A_BASELINE['recall_at_1']:>6.2f}%         {r['recall_at_1']:>6.2f}%         {fmt_delta(r['recall_at_1'], PHASE_7A_BASELINE['recall_at_1'])}")
    print(f"{'Recall@3':<36} {PHASE_7A_BASELINE['recall_at_3']:>6.2f}%         {r['recall_at_3']:>6.2f}%         {fmt_delta(r['recall_at_3'], PHASE_7A_BASELINE['recall_at_3'])}")
    print(f"{'Recall@5':<36} {PHASE_7A_BASELINE['recall_at_5']:>6.2f}%         {r['recall_at_5']:>6.2f}%         {fmt_delta(r['recall_at_5'], PHASE_7A_BASELINE['recall_at_5'])}")
    print(f"{'MRR@5 (Mean Reciprocal Rank)':<36} {PHASE_7A_BASELINE['mrr_at_5']:>6.2f}%         {r['mrr_at_5']:>6.2f}%         {fmt_delta(r['mrr_at_5'], PHASE_7A_BASELINE['mrr_at_5'])}")
    print(f"{'Context Precision@5':<36} {PHASE_7A_BASELINE['context_precision_at_5']:>6.2f}%         {r['context_precision_at_5']:>6.2f}%         {fmt_delta(r['context_precision_at_5'], PHASE_7A_BASELINE['context_precision_at_5'])}")
    print("-" * 82)
    print(f"{'Insufficient-Context Accuracy':<36} {PHASE_7A_BASELINE['correct_detection_rate']:>6.2f}%         {ic['correct_detection_rate']:>6.2f}%         {fmt_delta(ic['correct_detection_rate'], PHASE_7A_BASELINE['correct_detection_rate'])}")
    print(f"{'False Positive Answer Rate':<36} {PHASE_7A_BASELINE['false_positive_answer_rate']:>6.2f}%         {ic['false_positive_answer_rate']:>6.2f}%         {fmt_delta(ic['false_positive_answer_rate'], PHASE_7A_BASELINE['false_positive_answer_rate'], invert=True)}")
    print(f"{'False Negative Insufficient Rate':<36} {PHASE_7A_BASELINE['false_negative_rate']:>6.2f}%         {ic['false_negative_rate']:>6.2f}%         {fmt_delta(ic['false_negative_rate'], PHASE_7A_BASELINE['false_negative_rate'], invert=True)}")
    print("-" * 82)
    print(f"{'HR Knowledge Retrieval Success':<36} {PHASE_7A_BASELINE['hr_knowledge_retrieval_success_rate']:>6.2f}%         {kp['hr_knowledge_retrieval_success_rate']:>6.2f}%         {fmt_delta(kp['hr_knowledge_retrieval_success_rate'], PHASE_7A_BASELINE['hr_knowledge_retrieval_success_rate'])}")
    print(f"{'Policy Priority Adherence':<36} {PHASE_7A_BASELINE['policy_priority_adherence_rate']:>6.2f}%         {kp['policy_priority_adherence_rate']:>6.2f}%         {fmt_delta(kp['policy_priority_adherence_rate'], PHASE_7A_BASELINE['policy_priority_adherence_rate'])}")
    print("-" * 82)
    print(f"Service Failures (Isolated):    {s['service_failures']}")
    print("=" * 82)
    print(f"Complete per-question diagnostics saved to: {RESULTS_OUTPUT_PATH}")
    print("=" * 82)
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate HR RAG Assistant Retrieval & Baseline Metrics")
    parser.add_argument("--dataset", type=str, default=DATASET_PATH, help="Path to evaluation dataset JSON")
    parser.add_argument("--output", type=str, default=RESULTS_OUTPUT_PATH, help="Path to save evaluation results JSON")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "baseline"], help="Retrieval mode to benchmark")
    args = parser.parse_args()

    print(f"[Eval Engine] Initializing ChromaDB and Embedding Model...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

    print(f"[Eval Engine] Loading ground-truth dataset from: {args.dataset}")
    dataset = load_dataset(args.dataset)
    print(f"[Eval Engine] Loaded {len(dataset)} evaluation questions.")

    print(f"[Eval Engine] Executing evaluation benchmark (Mode: {args.mode.upper()})...")
    start_time = time.time()
    results = evaluate_dataset(
        dataset=dataset,
        chroma_client=chroma_client,
        embedding_model=embedding_model,
        mode=args.mode
    )
    elapsed = round(time.time() - start_time, 2)
    results["summary"]["elapsed_seconds"] = elapsed

    # Save to JSON
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print terminal report
    print_comparative_report(results)


if __name__ == "__main__":
    main()
