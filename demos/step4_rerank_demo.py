"""
step4_rerank_demo.py
--------------------
Step 4 Learning Lab: Cross-Encoder Reranking & 4-Way Retrieval Comparison.

Run this script to see:
  1. Part A: How a Cross-Encoder tokenizes `[CLS] query [SEP] doc [SEP]` with
     token_type_ids (unlike a Bi-Encoder that embeds query & doc separately).
  2. Part B: Side-by-side 4-way comparison across all 4 strategies:
       Vector-Only | BM25-Only | Hybrid (RRF) | Hybrid + Cross-Encoder Rerank
  3. Part C: How Cross-Encoder rescues XGBoost & LightGBM while pushing out
     false-positive "experience" matches, plus Stage-1 vs Stage-2 latency.
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.hybrid_retriever import HybridRetriever
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker, HybridRerankPipeline
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def inspect_cross_encoder_input(reranker: CrossEncoderReranker) -> None:
    print("\n" + "=" * 88)
    print("PART A: Bi-Encoder vs Cross-Encoder Tokenization")
    print("-" * 88)
    enc = reranker.tokenizer.encode("gradient boosting", "Title: XGBoost Developer")
    print("Pair input : ('gradient boosting', 'Title: XGBoost Developer')")
    print(f"Tokens     : {enc.tokens}")
    print(f"Type IDs   : {enc.type_ids}")
    print("Notice: type_id=0 is Query, type_id=1 is Document -> full cross-attention between them!")


def run_four_way_comparison(
    vector: VectorRetriever,
    bm25: BM25Retriever,
    hybrid: HybridRetriever,
    pipeline: HybridRerankPipeline,
) -> None:
    queries = [
        (
            "Find jobs requiring experience with gradient boosting.",
            "Cross-Encoder locks onto JOB-003 & JOB-005 (prob=0.98-0.99), drops NLP/CUDA, and lifts LightGBM (#7->#4)!",
        ),
        (
            "low-latency inference on graphics cards",
            "Real-world gotcha: MS MARCO Cross-Encoder favors 'low-latency...inference' (JOB-001) over 'GPU'/'CUDA'!",
        ),
        (
            "XGBoost SHAP credit scoring",
            "Exact technical query: precision check across all 4 strategies.",
        ),
        (
            "dbt Snowflake",
            "Exact acronym query: check score separation between JOB-011 and #2.",
        ),
    ]

    n_jobs = len(vector.jobs)
    for query, insight in queries:
        vec_hits = vector.search(query, top_k=5)
        bm25_hits = bm25.search(query, top_k=5)
        hyb_hits = hybrid.search(query, top_k=5, candidate_k=n_jobs)
        rerank_hits, s1_ms, s2_ms = pipeline.search_with_timing(
            query, top_k=5, candidate_k=12
        )

        print("\n" + "=" * 96)
        print(f"QUERY   : {query}")
        print(f"INSIGHT : {insight}")
        print(f"LATENCY : Stage 1 (Hybrid RRF) = {s1_ms:.1f} ms | Stage 2 (Cross-Encoder top-12) = {s2_ms:.1f} ms")
        print("-" * 96)
        print(
            f"  {'VECTOR-ONLY':<21} | {'BM25-ONLY':<21} | "
            f"{'HYBRID (RRF)':<21} | {'HYBRID + RERANK'}"
        )
        print("  " + "-" * 20 + "+-" + "-" * 21 + "+-" + "-" * 21 + "+-" + "-" * 27)

        for v, b, h, r in zip(vec_hits, bm25_hits, hyb_hits, rerank_hits):
            v_s = f"#{v.rank} {v.job.job_id} ({v.score:.2f})"
            b_s = f"#{b.rank} {b.job.job_id} ({b.score:.2f})"
            h_s = f"#{h.rank} {h.job.job_id} ({h.rrf_score:.4f})"
            delta = r.stage1_rank - r.rank
            move = f"^{delta:+d}" if delta != 0 else " ="
            r_s = f"#{r.rank} {r.job.job_id} (p={r.probability:.2f}) [{move}]"
            print(f"  {v_s:<21} | {b_s:<21} | {h_s:<21} | {r_s}")

        print("\n  Final Reranked Top-5:")
        for r in rerank_hits:
            print(
                f"    #{r.rank} {r.job.job_id} | {r.job.title:<38} | "
                f"logit={r.rerank_score:+6.2f} (prob={r.probability:.3f}) | "
                f"from RRF #{r.stage1_rank}"
            )


def main() -> None:
    jobs = get_sample_jobs()
    vector = VectorRetriever()
    vector.index(jobs)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(jobs)

    hybrid = HybridRetriever(vector, bm25, rrf_k=60)
    reranker = CrossEncoderReranker()
    pipeline = HybridRerankPipeline(hybrid, reranker)

    inspect_cross_encoder_input(reranker)
    run_four_way_comparison(vector, bm25, hybrid, pipeline)


if __name__ == "__main__":
    main()
