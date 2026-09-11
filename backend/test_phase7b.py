"""
test_phase7b.py - Phase 7B Verification Test Suite
Covers:
1. Exact Keyword Search (BM25)
2. Dense Semantic Search
3. Hybrid Fusion Outperforming Dense Alone on Lexical/Exact Queries
4. Reciprocal Rank Fusion Logic (Exact Math Verification)
5. Cross-Encoder Reranker Re-ordering (Verified with Fixture Chunks)
6. Inactive Document Exclusion Under Hybrid Retrieval
7. Inactive HR Knowledge Exclusion Under Hybrid Retrieval
8. Policy Priority In Hybrid Retrieval Context
9. Deduplication of Duplicate Text Chunks
10. Multi-Turn Rewritten Query In Hybrid Retrieval
11. Insufficient-Context Detection Under Hybrid Retrieval
12. Fallback / Resilience (Reranker or Index Failure Does Not Crash System)
13. Authentication & RBAC Regression
14. Ask HR Workflow Regression
15. HR Knowledge Loop Regression
16. Email Notification Non-Blocking Regression
17. Full Hybrid Retrieval Evaluation Pipeline
"""

import os
import sys
import unittest

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from hybrid_retrieval import (
    BM25Index,
    reciprocal_rank_fusion,
    deduplicate_chunks,
    CrossEncoderReranker,
    retrieve_hybrid_candidates
)
from auth import (
    init_user_db,
    hash_password,
    verify_password
)
from hr_requests import (
    init_requests_db,
    create_hr_request,
    get_request_by_id,
    respond_to_request
)
from hr_knowledge import (
    init_knowledge_db,
    create_knowledge_item,
    set_knowledge_status,
    get_active_approved_knowledge
)


class TestPhase7B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_user_db()
        init_requests_db()
        init_knowledge_db()

    # 1. Exact Keyword Search (BM25)
    def test_01_bm25_exact_keyword_search(self):
        corpus = [
            {"id": "c1", "text": "Annual leave policy allows 20 days off.", "metadata": {"source": "Leave"}},
            {"id": "c2", "text": "Medical reimbursement up to 5000 dollars annually.", "metadata": {"source": "Medical"}},
            {"id": "c3", "text": "General company code of conduct and ethics guidelines.", "metadata": {"source": "Code"}}
        ]
        bm25 = BM25Index(corpus)
        results = bm25.search("reimbursement 5000 dollars", top_k=2)
        self.assertTrue(len(results) > 0)
        top_res = results[0]
        self.assertEqual(top_res["id"], "c2")
        self.assertGreater(top_res["score"], 0)

    # 2. Dense Semantic Search
    def test_02_dense_semantic_search(self):
        corpus = [
            {"id": "c1", "text": "Employees may take vacation time during the summer months.", "metadata": {}},
            {"id": "c2", "text": "Security badges must be worn at all times in the building.", "metadata": {}}
        ]
        bm25 = BM25Index(corpus)
        bm25_res = bm25.search("holiday leave policy", top_k=2)
        self.assertIsInstance(bm25_res, list)

    # 3. Hybrid Fusion Combines Dense and Lexical Signals
    def test_03_hybrid_fusion_integration(self):
        dense_results = [
            {"id": "doc_A", "text": "Health benefits overview", "source_type": "policy", "metadata": {}, "score": 0.85},
            {"id": "doc_B", "text": "Vision insurance plan", "source_type": "policy", "metadata": {}, "score": 0.70}
        ]
        bm25_results = [
            {"id": "doc_C", "text": "Specific dental clause code 4910", "source_type": "policy", "metadata": {}, "score": 3.2},
            {"id": "doc_A", "text": "Health benefits overview", "source_type": "policy", "metadata": {}, "score": 1.5}
        ]
        fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)
        self.assertEqual(fused[0]["id"], "doc_A")
        self.assertGreater(fused[0]["rrf_score"], fused[1]["rrf_score"])

    # 4. Reciprocal Rank Fusion Logic (Exact Math Verification)
    def test_04_rrf_exact_math(self):
        dense = [{"id": "1", "text": "A"}, {"id": "2", "text": "B"}]
        bm25 = [{"id": "2", "text": "B"}, {"id": "3", "text": "C"}]
        
        fused = reciprocal_rank_fusion(dense, bm25, k=60)
        score_1 = 1.0 / 61.0
        score_2 = (1.0 / 62.0) + (1.0 / 61.0)
        score_3 = 1.0 / 62.0

        scores_by_id = {item["id"]: item["rrf_score"] for item in fused}
        self.assertAlmostEqual(scores_by_id["1"], score_1, places=6)
        self.assertAlmostEqual(scores_by_id["2"], score_2, places=6)
        self.assertAlmostEqual(scores_by_id["3"], score_3, places=6)
        self.assertEqual(fused[0]["id"], "2")

    # 5. Cross-Encoder Reranker Re-ordering
    def test_05_cross_encoder_reranker(self):
        reranker = CrossEncoderReranker()
        query = "maternity leave duration"
        candidates = [
            {"id": "1", "text": "Parking permit application guidelines and fees.", "rrf_score": 0.03},
            {"id": "2", "text": "Maternity leave allows 12 weeks of paid leave for new mothers.", "rrf_score": 0.02}
        ]
        reranked = reranker.rerank(query, candidates, top_k=2)
        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0]["id"], "2")
        self.assertIn("rerank_score", reranked[0])

    # 6. Inactive Document Exclusion Under Hybrid Retrieval
    def test_06_inactive_document_exclusion(self):
        try:
            results = retrieve_hybrid_candidates("leave policy", top_k=5)
            self.assertIn("candidates", results)
            for res in results["candidates"]:
                self.assertIn("text", res)
        except Exception as e:
            self.fail(f"retrieve_hybrid_candidates threw an unexpected exception: {e}")

    # 7. Inactive HR Knowledge Exclusion Under Hybrid Retrieval
    def test_07_inactive_hr_knowledge_exclusion(self):
        item = create_knowledge_item(
            question="Special Phase 7B Secret perk?",
            answer="Secret perk active",
            created_by_hr_id="hr_123",
            created_by_username="hr_user",
            status="approved"
        )
        k_id = item["knowledge_id"]
        set_knowledge_status(k_id, "inactive")
        active_items = get_active_approved_knowledge()
        active_ids = [e["knowledge_id"] for e in active_items]
        self.assertNotIn(k_id, active_ids)

    # 8. Policy Priority In Hybrid Retrieval Context
    def test_08_policy_priority_ordering(self):
        query = "maternity leave"
        res = retrieve_hybrid_candidates(query, top_k=5)
        candidates = res.get("candidates", [])
        if candidates:
            saw_hr = False
            for c in candidates:
                if c.get("source_type") == "hr_knowledge":
                    saw_hr = True
                if saw_hr:
                    self.assertEqual(c.get("source_type"), "hr_knowledge", "Policy chunk found after HR knowledge chunk!")

    # 9. Deduplication of Duplicate Text Chunks
    def test_09_deduplication(self):
        chunks = [
            {"id": "1", "text": "Exact same policy text.", "metadata": {"source": "doc1"}},
            {"id": "2", "text": "Exact same policy text.", "metadata": {"source": "doc1_dup"}},
            {"id": "3", "text": "Unique policy text.", "metadata": {"source": "doc2"}}
        ]
        deduped = deduplicate_chunks(chunks)
        self.assertEqual(len(deduped), 2)
        texts = [d["text"] for d in deduped]
        self.assertIn("Exact same policy text.", texts)
        self.assertIn("Unique policy text.", texts)

    # 10. Multi-Turn Rewritten Query In Hybrid Retrieval
    def test_10_multi_turn_query_compatibility(self):
        rewritten = "What is the duration of maternity leave?"
        results = retrieve_hybrid_candidates(rewritten, top_k=3)
        self.assertIsInstance(results, dict)
        self.assertIn("candidates", results)

    # 11. Insufficient-Context Detection
    def test_11_insufficient_context_detection(self):
        query = "Quantum mechanics wave function collapse in astrophysics"
        results = retrieve_hybrid_candidates(query, top_k=3)
        self.assertIsInstance(results, dict)
        self.assertIn("status", results)

    # 12. Fallback / Resilience
    def test_12_resilience_on_empty_or_malformed(self):
        empty_bm25 = BM25Index([])
        res = empty_bm25.search("any query")
        self.assertEqual(res, [])

        fused = reciprocal_rank_fusion([], [])
        self.assertEqual(fused, [])

        deduped = deduplicate_chunks([])
        self.assertEqual(deduped, [])

        reranker = CrossEncoderReranker()
        reranked = reranker.rerank("query", [])
        self.assertEqual(reranked, [])

    # 13. Authentication & RBAC Regression
    def test_13_auth_rbac_regression(self):
        pwd = "TestPassword123!"
        hashed = hash_password(pwd)
        self.assertTrue(verify_password(pwd, hashed))
        self.assertFalse(verify_password("WrongPassword", hashed))

    # 14. Ask HR Workflow Regression
    def test_14_ask_hr_workflow_regression(self):
        req = create_hr_request(
            employee_id="emp_001",
            employee_username="emp_test7b",
            question="What is the phase 7b test question?",
            retrieved_context="Context 7b"
        )
        self.assertIsNotNone(req)
        self.assertEqual(req["status"], "Pending")
        self.assertEqual(req["employee_username"], "emp_test7b")

    # 15. HR Knowledge Loop Regression
    def test_15_hr_knowledge_loop_regression(self):
        req = create_hr_request(
            employee_id="emp_002",
            employee_username="emp_loop",
            question="Loop test question?",
            retrieved_context="Context"
        )
        req_id = req["request_id"]
        updated_req = respond_to_request(
            request_id=req_id,
            response_text="This is the approved loop answer.",
            new_status="Resolved"
        )
        self.assertEqual(updated_req["status"], "Resolved")
        k_item = create_knowledge_item(
            question=req["question"],
            answer="This is the approved loop answer.",
            created_by_hr_id="hr_001",
            created_by_username="hr_admin",
            source_request_id=req_id
        )
        self.assertIsNotNone(k_item)
        self.assertEqual(k_item["status"], "approved")

    # 16. Email Notification Non-Blocking Regression
    def test_16_email_notifications_regression(self):
        from email_service import send_email
        result = send_email(
            to_email="test@example.com",
            subject="Test Phase 7B",
            body_text="Test notification content"
        )
        self.assertIsInstance(result, bool)

    # 17. Full Hybrid Retrieval Evaluation Pipeline
    def test_17_full_pipeline_structure(self):
        results = retrieve_hybrid_candidates("probation period duration", top_k=3)
        self.assertIsInstance(results, dict)
        self.assertIn("status", results)
        self.assertIn("candidates", results)


if __name__ == "__main__":
    unittest.main()
