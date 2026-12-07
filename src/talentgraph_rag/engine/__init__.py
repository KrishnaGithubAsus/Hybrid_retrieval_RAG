"""Unified retrieval engine and quantitative IR evaluation."""

from talentgraph_rag.engine.evaluate_retrieval import (
    EvalCase,
    get_eval_cases,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_benchmark,
)
from talentgraph_rag.engine.retrieval_engine import AdvancedRetrievalEngine, ComparisonReport

__all__ = [
    "AdvancedRetrievalEngine",
    "ComparisonReport",
    "EvalCase",
    "get_eval_cases",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_benchmark",
]
