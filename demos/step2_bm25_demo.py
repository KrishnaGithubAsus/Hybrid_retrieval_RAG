"""
step2_bm25_demo.py
------------------
Step 2 Learning Lab: BM25 Keyword Retrieval vs. Vector-Only Retrieval.

Run this script to see:
  1. How BM25 IDF weights rare technical terms (xgboost, dbt, snowflake)
     above common words (python, engineer, remote).
  2. How TF saturation (k1=1.5) prevents keyword stuffing from exploding scores.
  3. Side-by-side comparison: where BM25 beats Vector search AND where BM25 fails
     because it cannot understand synonyms or concepts.
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever, tokenize_lexical
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def show_idf_insights(bm25: BM25Retriever) -> None:
    print("\n" + "=" * 78)
    print("PART A: IDF (Inverse Document Frequency) - Rarity Drives Relevance")
    print("-" * 78)
    probe_terms = ["xgboost", "lightgbm", "dbt", "cuda", "python", "remote", "engineer"]
    n_docs = len(bm25.jobs)
    for term in probe_terms:
        df = bm25.doc_freqs.get(term, 0)
        idf = bm25.idf_map.get(term, 0.0)
        print(f"  term={term:<10} | appears in {df:>2}/{n_docs} jobs | IDF = {idf:.4f}")


def show_tf_saturation(k1: float = 1.5) -> None:
    print("\n" + "=" * 78)
    print(f"PART B: TF Saturation Curve (k1={k1}, normalized length = 1.0)")
    print("-" * 78)
    for tf in [1, 2, 3, 5, 10, 50]:
        tf_weight = (tf * (k1 + 1.0)) / (tf + k1)
        print(f"  raw tf={tf:>2}  -->  BM25 TF factor = {tf_weight:.4f} (max possible = {k1 + 1.0:.2f})")
    print("  Notice: going from 1 -> 2 mentions adds +0.43, while 10 -> 50 adds only +0.25!")


def compare_vector_vs_bm25(vector: VectorRetriever, bm25: BM25Retriever) -> None:
    experiments = [
        (
            "Find jobs requiring experience with gradient boosting.",
            "BM25 finds literal 'gradient boosting' (JOB-003, JOB-005), "
            "but gives 0.0 to XGBoost Developer & LightGBM Engineer!",
        ),
        (
            "XGBoost SHAP credit scoring",
            "BM25 locks onto JOB-001 with huge margin; irrelevant jobs score 0.0000.",
        ),
        (
            "dbt Snowflake",
            "Exact acronym match: BM25 cleanly separates JOB-011 from everything else.",
        ),
        (
            "low-latency inference on graphics cards",
            "Synonym trap! No literal 'CUDA' or 'GPU' -> BM25 misses JOB-006 while Vector finds it!",
        ),
    ]

    for query, takeaway in experiments:
        vec_hits = vector.search(query, top_k=5)
        bm25_hits = bm25.search(query, top_k=5)

        print("\n" + "=" * 78)
        print(f"QUERY    : {query}")
        print(f"TOKENS   : {tokenize_lexical(query)}")
        print(f"TAKEAWAY : {takeaway}")
        print("-" * 78)
        print(f"  {'VECTOR-ONLY (cosine sim)':<37} | {'BM25-ONLY (unbounded score)'}")
        print("  " + "-" * 36 + "+-" + "-" * 37)
        for v, b in zip(vec_hits, bm25_hits):
            v_str = f"#{v.rank} {v.job.job_id} ({v.score:.3f}) {v.job.title[:16]}"
            b_str = f"#{b.rank} {b.job.job_id} ({b.score:.2f}) {b.job.title[:16]}"
            print(f"  {v_str:<37} | {b_str}")

        # Show per-term BM25 breakdown for the #1 BM25 match
        top_explained = bm25.explain(query, top_k=1)
        if top_explained:
            top_res, parts = top_explained[0]
            if parts:
                terms_str = ", ".join(
                    f"{p.term}(tf={p.tf}, idf={p.idf:.2f} -> +{p.term_score:.2f})"
                    for p in parts
                )
                print(f"  BM25 #1 ({top_res.job.job_id}) term math: {terms_str}")
            else:
                print(f"  BM25 #1 ({top_res.job.job_id}) term math: NO matching tokens (score=0.00)")


def main() -> None:
    jobs = get_sample_jobs()
    vector = VectorRetriever()
    vector.index(jobs)

    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.index(jobs)

    show_idf_insights(bm25)
    show_tf_saturation(k1=bm25.k1)
    compare_vector_vs_bm25(vector, bm25)


if __name__ == "__main__":
    main()
