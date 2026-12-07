"""
step5_filter_demo.py
--------------------
Step 5 Learning Lab: Metadata Filtering (Post-Filtering Trap vs. Pre-Filtering).

Run this script to see:
  1. Part A: Why Post-Filtering (retrieve top-K, then filter) collapses recall
     and wastes Stage-2 Cross-Encoder latency on invalid candidates.
  2. Part B: How Pre-Filtering restricts Vector, BM25, Hybrid RRF, and
     Cross-Encoder reranking to valid jobs FIRST, preserving full top-K recall.
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.hybrid_retriever import HybridRetriever
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter, allowed_ids_for_filter, matches_filter
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker, HybridRerankPipeline
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def demonstrate_post_vs_pre_filter(
    hybrid: HybridRetriever,
    pipeline: HybridRerankPipeline,
) -> None:
    jobs = hybrid.vector.jobs
    query = "Find jobs requiring experience with gradient boosting."
    flt = MetadataFilter(
        remote_only=True,
        max_experience=3,
        min_salary=145000,
    )

    print("\n" + "=" * 90)
    print("PART A: The Post-Filtering Trap vs. Pre-Filtering")
    print(f"QUERY  : {query}")
    print(f"FILTER : {flt.describe()}")
    print("-" * 90)

    # 1. Naive Post-Filtering: retrieve top-5 BEFORE filtering, then drop mismatches
    raw_top5 = hybrid.search(query, top_k=5, candidate_k=len(jobs))
    post_filtered = [res for res in raw_top5 if matches_filter(res.job, flt)]

    print(f"\n[1] POST-FILTERING on Hybrid top-5 -> survived: {len(post_filtered)}/5")
    for res in raw_top5:
        status = "KEEP" if matches_filter(res.job, flt) else "DROP"
        print(
            f"    {status} | RRF #{res.rank} {res.job.job_id} | {res.job.title:<32} | "
            f"remote={res.job.remote}, exp={res.job.experience_years}y, max=${res.job.salary_max:,}"
        )
    print("    -> Notice: JOB-001 (XGBoost Developer: remote=True, 3y, $180k) was MISSED completely!")

    # 2. Pre-Filtering: apply metadata filter FIRST, then score & rerank valid jobs only
    allowed_ids = allowed_ids_for_filter(jobs, flt)
    assert allowed_ids is not None
    pre_hybrid = hybrid.search(query, top_k=5, candidate_k=len(jobs), allowed_job_ids=allowed_ids)
    pre_reranked, s1_ms, s2_ms = pipeline.search_with_timing(
        query, top_k=5, candidate_k=12, allowed_job_ids=allowed_ids
    )

    print(f"\n[2] PRE-FILTERING -> {len(allowed_ids)} valid jobs in pool, returned {len(pre_reranked)}/5:")
    print(f"    Latency: Stage 1 = {s1_ms:.1f} ms | Stage 2 (only {len(allowed_ids)} docs!) = {s2_ms:.1f} ms")
    for res in pre_reranked:
        print(
            f"    #{res.rank} {res.job.job_id} | {res.job.title:<35} | "
            f"prob={res.probability:.3f} (logit={res.rerank_score:+5.2f}) | "
            f"remote={res.job.remote}, exp={res.job.experience_years}y, max=${res.job.salary_max:,}"
        )
    print(f"    (Hybrid pre-filter top-1 was {pre_hybrid[0].job.job_id}: {pre_hybrid[0].job.title})")


def demonstrate_four_way_prefiltered(
    vector: VectorRetriever,
    bm25: BM25Retriever,
    hybrid: HybridRetriever,
    pipeline: HybridRerankPipeline,
) -> None:
    jobs = vector.jobs
    query = "XGBoost Python machine learning"
    flt = MetadataFilter(
        locations=["New York", "Austin"],
        remote_only=True,
        max_experience=3,
        min_salary=125000,
    )
    allowed_ids = allowed_ids_for_filter(jobs, flt)
    assert allowed_ids is not None

    vec_hits = vector.search(query, top_k=4, allowed_job_ids=allowed_ids)
    bm25_hits = bm25.search(query, top_k=4, allowed_job_ids=allowed_ids)
    hyb_hits = hybrid.search(query, top_k=4, candidate_k=len(jobs), allowed_job_ids=allowed_ids)
    rerank_hits = pipeline.search(query, top_k=4, candidate_k=12, allowed_job_ids=allowed_ids)

    print("\n" + "=" * 90)
    print("PART B: 4-Way Pre-Filtered Retrieval Comparison")
    print(f"QUERY  : {query}")
    print(f"FILTER : {flt.describe()} ({len(allowed_ids)} matching jobs)")
    print("-" * 90)
    print(f"  {'VECTOR-ONLY':<20} | {'BM25-ONLY':<20} | {'HYBRID (RRF)':<20} | {'HYBRID + RERANK'}")
    print("  " + "-" * 19 + "+-" + "-" * 20 + "+-" + "-" * 20 + "+-" + "-" * 24)
    for v, b, h, r in zip(vec_hits, bm25_hits, hyb_hits, rerank_hits):
        v_s = f"#{v.rank} {v.job.job_id} ({v.score:.2f})"
        b_s = f"#{b.rank} {b.job.job_id} ({b.score:.2f})"
        h_s = f"#{h.rank} {h.job.job_id} ({h.rrf_score:.4f})"
        r_s = f"#{r.rank} {r.job.job_id} (p={r.probability:.2f})"
        print(f"  {v_s:<20} | {b_s:<20} | {h_s:<20} | {r_s}")


def main() -> None:
    jobs = get_sample_jobs()
    vector = VectorRetriever()
    vector.index(jobs)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(jobs)

    hybrid = HybridRetriever(vector, bm25, rrf_k=60)
    reranker = CrossEncoderReranker()
    pipeline = HybridRerankPipeline(hybrid, reranker)

    demonstrate_post_vs_pre_filter(hybrid, pipeline)
    demonstrate_four_way_prefiltered(vector, bm25, hybrid, pipeline)


if __name__ == "__main__":
    main()
