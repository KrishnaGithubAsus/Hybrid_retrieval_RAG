"""
step1_baseline_demo.py
----------------------
Step 1 Learning Lab: Why Vector-Only Retrieval Isn't Enough.

Run this script to see:
  1. Where semantic vector search shines (conceptual queries).
  2. Where vector search alone has blind spots (exact technical terms,
     acronyms, and framework names like XGBoost / LightGBM / CUDA / dbt).
"""

import _bootstrap  # noqa: F401

from talentgraph_rag.data.jobs_dataset import get_sample_jobs
from talentgraph_rag.retrieval.vector_retriever import VectorRetriever


def print_results(query: str, note: str, results) -> None:
    print("\n" + "=" * 76)
    print(f"QUERY : {query}")
    print(f"FOCUS : {note}")
    print("-" * 76)
    for r in results:
        skills_preview = ", ".join(r.job.skills[:4])
        print(
            f"  #{r.rank} | sim={r.score:.4f} | {r.job.job_id} | "
            f"{r.job.title} ({r.job.location}, {r.job.experience_years}y+, "
            f"${r.job.salary_max:,})"
        )
        print(f"       Skills: {skills_preview}")


def main() -> None:
    jobs = get_sample_jobs()
    print(f"Loaded {len(jobs)} sample TalentGraph job postings.")
    print("Indexing jobs with all-MiniLM-L6-v2 (ONNX Runtime)...")

    retriever = VectorRetriever()
    retriever.index(jobs)
    print(f"Indexed {len(jobs)} jobs -> embedding matrix shape: {retriever.embeddings.shape}")

    experiments = [
        (
            "Find jobs requiring experience with gradient boosting.",
            "Look at the ranks & scores of XGBoost Developer (JOB-001) and LightGBM Engineer (JOB-002) "
            "even though neither text literally says 'gradient boosting'!",
        ),
        (
            "XGBoost SHAP credit scoring",
            "Exact technical stack query: does JOB-001 dominate cleanly, or do generic ML roles crowd it?",
        ),
        (
            "dbt Snowflake",
            "Exact tool acronyms: notice how dense embeddings compress rare tool tokens.",
        ),
        (
            "GPU kernel performance engineer",
            "Conceptual query: notice how vector search finds CUDA (JOB-006) without exact word 'GPU kernel performance'.",
        ),
    ]

    for query, note in experiments:
        results = retriever.search(query, top_k=5)
        print_results(query, note, results)


if __name__ == "__main__":
    main()
