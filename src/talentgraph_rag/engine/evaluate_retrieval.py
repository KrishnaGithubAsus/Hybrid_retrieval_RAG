"""
evaluate_retrieval.py
---------------------
Step 7 Quantitative Evaluation Suite.

Measures standard Information Retrieval metrics across a curated benchmark of
7 TalentGraph queries comparing all 4 core strategies (+ Query Rewrite mode):
  - Precision@K : Fraction of top-K results that are relevant
  - Recall@K    : Fraction of all relevant jobs captured in top-K
  - MRR         : Mean Reciprocal Rank of the first relevant result (1/rank)
  - nDCG@K      : Normalized Discounted Cumulative Gain (position-aware ranking quality)
  - Avg Latency : Milliseconds per query
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Set

from talentgraph_rag.engine.retrieval_engine import AdvancedRetrievalEngine
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter


@dataclass(frozen=True)
class EvalCase:
    """A labeled retrieval evaluation query with ground-truth relevant job IDs."""

    name: str
    query: str
    relevant_ids: Set[str]
    metadata_filter: Optional[MetadataFilter] = None


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(retrieved_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for jid in top if jid in relevant_ids)
    return hits / len(top)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for jid in retrieved_ids[:k] if jid in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    for idx, jid in enumerate(retrieved_ids, start=1):
        if jid in relevant_ids:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Binary-relevance nDCG@K."""
    top = list(retrieved_ids[:k])
    dcg = sum(
        (1.0 / math.log2(rank + 1))
        for rank, jid in enumerate(top, start=1)
        if jid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def get_eval_cases() -> List[EvalCase]:
    """Curated benchmark covering conceptual, exact-keyword, filtered, and synonym queries."""
    return [
        EvalCase(
            name="Gradient Boosting (Umbrella Concept)",
            query="Find jobs requiring experience with gradient boosting.",
            relevant_ids={"JOB-001", "JOB-002", "JOB-003", "JOB-005"},
        ),
        EvalCase(
            name="Exact Technical Stack (XGBoost SHAP)",
            query="XGBoost SHAP credit scoring",
            relevant_ids={"JOB-001"},
        ),
        EvalCase(
            name="Rare Tool Acronyms (dbt Snowflake)",
            query="dbt Snowflake",
            relevant_ids={"JOB-011"},
        ),
        EvalCase(
            name="Synonym Trap (Graphics Cards -> CUDA)",
            query="low-latency inference on graphics cards",
            relevant_ids={"JOB-006"},
        ),
        EvalCase(
            name="RAG / Search Architecture",
            query="hybrid search BM25 Reciprocal Rank Fusion reranker",
            relevant_ids={"JOB-007"},
        ),
        EvalCase(
            name="Pre-Filtered Tabular ML (Remote, <=3y, $145k+)",
            query="Find jobs requiring experience with gradient boosting.",
            relevant_ids={"JOB-001", "JOB-003"},
            metadata_filter=MetadataFilter(
                remote_only=True,
                max_experience=3,
                min_salary=145000,
            ),
        ),
        EvalCase(
            name="Time-Series Forecasting with LightGBM",
            query="hourly energy demand forecasting time series",
            relevant_ids={"JOB-015"},
        ),
    ]


def run_benchmark(top_k: int = 5, include_llm_rewrite: bool = True) -> None:
    engine = AdvancedRetrievalEngine()
    cases = get_eval_cases()

    modes = ["vector", "bm25", "hybrid", "hybrid_rerank"]
    if include_llm_rewrite and engine.llm.is_available():
        modes.append("rewrite_rerank")

    agg: Dict[str, Dict[str, List[float]]] = {
        m: {"p": [], "r": [], "mrr": [], "ndcg": [], "ms": []} for m in modes
    }

    print("=" * 94)
    print(f"TALENTGRAPH RETRIEVAL BENCHMARK ({len(cases)} Queries, K={top_k})")
    print("=" * 94)

    for case in cases:
        # Baseline (preprocessed, no LLM rewrite)
        report = engine.compare(
            case.query,
            top_k=top_k,
            metadata_filter=case.metadata_filter,
            use_preprocess=True,
            use_query_rewrite=False,
        )
        mode_ids = {
            "vector": ([r.job.job_id for r in report.vector_results], report.latencies_ms["vector_ms"]),
            "bm25": (
                [r.job.job_id for r in report.bm25_results if r.score > 0.0],
                report.latencies_ms["bm25_ms"],
            ),
            "hybrid": ([r.job.job_id for r in report.hybrid_results], report.latencies_ms["hybrid_ms"]),
            "hybrid_rerank": (
                [r.job.job_id for r in report.rerank_results],
                report.latencies_ms["hybrid_rerank_ms"],
            ),
        }

        if "rewrite_rerank" in modes:
            rw_report = engine.compare(
                case.query,
                top_k=top_k,
                metadata_filter=case.metadata_filter,
                use_preprocess=True,
                use_query_rewrite=True,
            )
            mode_ids["rewrite_rerank"] = (
                [r.job.job_id for r in rw_report.rerank_results],
                rw_report.latencies_ms["query_intel_ms"] + rw_report.latencies_ms["hybrid_rerank_ms"],
            )

        print(f"\nCase: {case.name}")
        print(f"  Relevant: {sorted(case.relevant_ids)}")
        for m in modes:
            ids, ms = mode_ids[m]
            p = precision_at_k(ids, case.relevant_ids, top_k)
            r = recall_at_k(ids, case.relevant_ids, top_k)
            mrr = reciprocal_rank(ids, case.relevant_ids)
            ndcg = ndcg_at_k(ids, case.relevant_ids, top_k)

            agg[m]["p"].append(p)
            agg[m]["r"].append(r)
            agg[m]["mrr"].append(mrr)
            agg[m]["ndcg"].append(ndcg)
            agg[m]["ms"].append(ms)

            print(
                f"  {m:<15} | top-{top_k}={ids} | R@{top_k}={r:.2f} MRR={mrr:.2f} nDCG={ndcg:.2f} ({ms:.1f}ms)"
            )

    print("\n" + "=" * 94)
    print(f"AGGREGATE BENCHMARK SUMMARY (Mean across {len(cases)} queries, K={top_k})")
    print("-" * 94)
    print(
        f"  {'STRATEGY':<18} | {'Precision@K':>11} | {'Recall@K':>9} | "
        f"{'MRR':>7} | {'nDCG@K':>7} | {'Avg Latency':>12}"
    )
    print("  " + "-" * 17 + "+-" + "-" * 11 + "+-" + "-" * 9 + "+-" + "-" * 7 + "+-" + "-" * 7 + "+-" + "-" * 12)
    for m in modes:
        n = len(cases)
        mp = sum(agg[m]["p"]) / n
        mr = sum(agg[m]["r"]) / n
        mmrr = sum(agg[m]["mrr"]) / n
        mndcg = sum(agg[m]["ndcg"]) / n
        mms = sum(agg[m]["ms"]) / n
        print(
            f"  {m:<18} | {mp:>11.3f} | {mr:>9.3f} | {mmrr:>7.3f} | {mndcg:>7.3f} | {mms:>9.1f} ms"
        )


if __name__ == "__main__":
    run_benchmark(top_k=5, include_llm_rewrite=True)
