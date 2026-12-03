"""Tests for Hybrid BM25+LSA RRF retrieval and IR evaluation harness."""

from __future__ import annotations

from pharm_assist.rag.eval_harness import HybridPharmaRetriever, evaluate_retrieval


def test_hybrid_rrf_retriever_ranks_relevant_fda_label_first() -> None:
    docs = [
        ("warfarin", "Warfarin sodium anticoagulation requires INR monitoring; CYP2C9 and VKORC1 alter dose."),
        ("metformin", "Metformin carries a boxed warning for lactic acidosis when eGFR is below 30."),
        ("clopidogrel", "Clopidogrel requires CYP2C19 bioactivation; avoid omeprazole."),
    ]
    ret = HybridPharmaRetriever(rrf_k=60, svd_components=2)
    ret.index(docs)
    metrics = evaluate_retrieval(
        ret,
        [
            ("INR monitoring and VKORC1 warfarin dosing", {"warfarin"}),
            ("lactic acidosis eGFR below 30", {"metformin"}),
            ("CYP2C19 omeprazole clopidogrel", {"clopidogrel"}),
        ],
        mode="hybrid",
        k=3,
    )
    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg_at_3"] == 1.0
