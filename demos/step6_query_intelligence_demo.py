"""
step6_query_intelligence_demo.py
--------------------------------
Step 6 Learning Lab: Query Rewriting, Multi-Query Retrieval & HyDE (via Ollama).

Run this script to see:
  1. Part A: Deterministic Query Preprocessing + LLM Query Rewriting (`llama3.2:1b`)
     and how expanding "gradient boosting" -> XGBoost / LightGBM / CatBoost fixes
     the exact Stage-1 & Stage-2 gap we saw in Steps 4 and 5!
  2. Part B: Multi-Query Retrieval + Multi-RRF + Cross-Encoder Reranking.
  3. Part C: HyDE (Hypothetical Document Embeddings) on conceptual queries like
     "low-latency inference on graphics cards".
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.query.ollama_client import OllamaClient
from talentgraph_rag.query.query_processor import (
    QueryIntelligence,
    hyde_vector_search,
    multi_query_hybrid_rerank,
    preprocess_query,
)
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.hybrid_retriever import HybridRetriever
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter, allowed_ids_for_filter
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker, HybridRerankPipeline
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def main() -> None:
    jobs = get_sample_jobs()
    vector = VectorRetriever()
    vector.index(jobs)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(jobs)

    hybrid = HybridRetriever(vector, bm25, rrf_k=60)
    reranker = CrossEncoderReranker()
    baseline_pipeline = HybridRerankPipeline(hybrid, reranker)

    llm = OllamaClient(model="llama3.2:1b")
    qi = QueryIntelligence(llm=llm)
    print(f"Ollama ({llm.model}) reachable: {llm.is_available()}")

    # ------------------------------------------------------------------
    # PART A & B: Query Rewriting + Multi-Query + Pre-Filtered Reranking
    # ------------------------------------------------------------------
    query1 = "Find jobs requiring experience with gradient boosting."
    flt = MetadataFilter(remote_only=True, max_experience=3, min_salary=145000)
    allowed_ids = allowed_ids_for_filter(jobs, flt)

    pre_q = preprocess_query(query1)
    rewritten_q = qi.rewrite_query(query1)
    multi_qs = qi.generate_multi_queries(query1, n=3)

    print("\n" + "=" * 90)
    print("PART A: Query Preprocessing & LLM Rewriting")
    print(f"  Original     : {query1}")
    print(f"  Preprocessed : {pre_q}")
    print(f"  LLM Rewritten: {rewritten_q}")
    print("  Multi-Query List:")
    for i, mq in enumerate(multi_qs, start=1):
        print(f"    Q{i}: {mq}")

    print("\n" + "=" * 90)
    print("PART B: Solving the Step 5 Gap (Same Pre-Filter: remote=True, exp<=3y, $145k+)")
    print("-" * 90)
    before_hits = baseline_pipeline.search(query1, top_k=5, allowed_job_ids=allowed_ids)
    after_hits = multi_query_hybrid_rerank(
        queries=multi_qs,
        rerank_query=rewritten_q,
        hybrid=hybrid,
        reranker=reranker,
        top_k=5,
        candidate_k=12,
        allowed_job_ids=allowed_ids,
    )

    print("  [BEFORE - Raw Query -> Hybrid + Rerank]")
    for r in before_hits:
        print(f"    #{r.rank} {r.job.job_id} | {r.job.title:<35} | prob={r.probability:.3f} (logit={r.rerank_score:+5.2f})")

    print("\n  [AFTER  - Multi-Query RRF + Rewritten Query Rerank]")
    for r in after_hits:
        print(f"    #{r.rank} {r.job.job_id} | {r.job.title:<35} | prob={r.probability:.3f} (logit={r.rerank_score:+5.2f})")

    # Also show unfiltered Multi-Query + Rerank on all 15 jobs!
    print("\n  [UNFILTERED Across All 15 Jobs - Multi-Query RRF + Rewritten Query Rerank]")
    all_after = multi_query_hybrid_rerank(
        queries=multi_qs,
        rerank_query=rewritten_q,
        hybrid=hybrid,
        reranker=reranker,
        top_k=5,
        candidate_k=12,
        allowed_job_ids=None,
    )
    for r in all_after:
        print(f"    #{r.rank} {r.job.job_id} | {r.job.title:<38} | prob={r.probability:.3f} (logit={r.rerank_score:+5.2f})")

    # ------------------------------------------------------------------
    # PART C: HyDE (Hypothetical Document Embeddings)
    # ------------------------------------------------------------------
    query2 = "low-latency inference on graphics cards"
    hypo_doc = qi.generate_hypothetical_job(query2)
    raw_vec_hits = vector.search(query2, top_k=4)
    hyde_hits = hyde_vector_search(vector, hypo_doc, top_k=4)

    print("\n" + "=" * 90)
    print("PART C: HyDE (Hypothetical Document Embeddings)")
    print(f"  Raw Query : {query2}")
    print("  Generated Hypothetical Job Snippet:")
    for line in hypo_doc.splitlines():
        print(f"    > {line}")
    print("-" * 90)
    print(f"  {'RAW VECTOR SEARCH':<40} | {'HyDE VECTOR SEARCH'}")
    print("  " + "-" * 39 + "+-" + "-" * 42)
    for rv, hv in zip(raw_vec_hits, hyde_hits):
        r_s = f"#{rv.rank} {rv.job.job_id} (sim={rv.score:.3f}) {rv.job.title[:16]}"
        h_s = f"#{hv.rank} {hv.job.job_id} (sim={hv.score:.3f}) {hv.job.title[:18]}"
        print(f"  {r_s:<40} | {h_s}")


if __name__ == "__main__":
    main()
