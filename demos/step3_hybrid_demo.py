"""
step3_hybrid_demo.py
--------------------
Step 3 Learning Lab: Why Naive Score Addition Fails & How RRF Fixes It.

Run this script to see:
  1. Part A: Naive `vector_score + bm25_score` lets unbounded BM25 drown out Vector Search.
  2. Part B: Transparent RRF math (`1 / (60 + rank)`) showing exact per-retriever ranks.
  3. Part C: 3-way comparison: Vector-Only vs BM25-Only vs Hybrid (RRF).
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.hybrid_retriever import HybridRetriever
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def show_naive_sum_failure(vector: VectorRetriever, bm25: BM25Retriever, query: str) -> None:
    print("\n" + "=" * 84)
    print("PART A: Why You Should NEVER Simply Add Raw Scores (vector + bm25)")
    print(f"QUERY : {query}")
    print("-" * 84)

    vec_map = {r.job.job_id: r for r in vector.search(query, top_k=len(vector.jobs))}
    bm25_map = {r.job.job_id: r for r in bm25.search(query, top_k=len(bm25.jobs))}

    naive_rows = []
    for job in vector.jobs:
        v = vec_map[job.job_id].score
        b = bm25_map[job.job_id].score
        naive_rows.append((v + b, v, b, job))
    naive_rows.sort(key=lambda x: x[0], reverse=True)

    for rank, (total, v, b, job) in enumerate(naive_rows[:4], start=1):
        print(
            f"  #{rank} | naive_sum={total:5.2f} (vec={v:.3f} + bm25={b:.2f}) | "
            f"{job.job_id} {job.title}"
        )
    print("  Notice: BM25's 3.71 on 'low-latency inference' completely swamps Vector's #1 CUDA match!")


def compare_three_ways(
    vector: VectorRetriever,
    bm25: BM25Retriever,
    hybrid: HybridRetriever,
) -> None:
    queries = [
        (
            "Find jobs requiring experience with gradient boosting.",
            "RRF combines Vector's LightGBM/XGBoost recall with BM25's exact CatBoost/ML matches!",
        ),
        (
            "low-latency inference on graphics cards",
            "Both Vector (#1) and BM25 (#2) agree on CUDA (JOB-006), so RRF puts JOB-006 back on top!",
        ),
        (
            "XGBoost SHAP credit scoring",
            "Exact stack query: JOB-001 dominates both lists and stays #1 cleanly.",
        ),
    ]

    for query, insight in queries:
        vec_hits = vector.search(query, top_k=5)
        bm25_hits = bm25.search(query, top_k=5)
        hyb_hits = hybrid.search(query, top_k=5, candidate_k=len(vector.jobs))

        print("\n" + "=" * 84)
        print(f"QUERY   : {query}")
        print(f"INSIGHT : {insight}")
        print("-" * 84)
        print(f"  {'VECTOR-ONLY':<25} | {'BM25-ONLY':<25} | {'HYBRID (RRF, k=60)'}")
        print("  " + "-" * 24 + "+-" + "-" * 25 + "+-" + "-" * 30)

        for v, b, h in zip(vec_hits, bm25_hits, hyb_hits):
            v_str = f"#{v.rank} {v.job.job_id} ({v.score:.3f})"
            b_str = f"#{b.rank} {b.job.job_id} ({b.score:.2f})"
            vr = f"v#{h.vector_rank}" if h.vector_rank is not None else "v-"
            br = f"b#{h.bm25_rank}" if h.bm25_rank is not None else "b-"
            h_str = f"#{h.rank} {h.job.job_id} ({h.rrf_score:.4f}) [{vr},{br}]"
            print(f"  {v_str:<25} | {b_str:<25} | {h_str}")

        print("\n  Hybrid (RRF) Top-5 Titles:")
        for h in hyb_hits:
            v_part = f"1/(60+{h.vector_rank})={1/(60+h.vector_rank):.5f}" if h.vector_rank else "0"
            b_part = f"1/(60+{h.bm25_rank})={1/(60+h.bm25_rank):.5f}" if h.bm25_rank else "0"
            print(
                f"    #{h.rank} {h.job.job_id} | {h.job.title:<38} | "
                f"rrf={h.rrf_score:.5f} ({v_part} + {b_part})"
            )


def main() -> None:
    jobs = get_sample_jobs()
    vector = VectorRetriever()
    vector.index(jobs)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(jobs)

    hybrid = HybridRetriever(vector, bm25, rrf_k=60)

    show_naive_sum_failure(vector, bm25, "low-latency inference on graphics cards")
    compare_three_ways(vector, bm25, hybrid)


if __name__ == "__main__":
    main()
