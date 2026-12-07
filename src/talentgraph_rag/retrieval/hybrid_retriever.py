"""
hybrid_retriever.py
-------------------
Step 3: Hybrid Retrieval with Reciprocal Rank Fusion (RRF).

Combines Dense Vector Search (semantic similarity) and Okapi BM25 (exact
lexical matching) using rank positions instead of incompatible raw scores:

    RRF(doc) = sum_r  weight_r / (k + rank_r(doc))

Default k = 60 (Cormack et al., 2009):
  - Scale-invariant: cosine similarity in [-1, 1] and unbounded BM25 scores
    never compete directly.
  - Consensus reward: a job ranking well in BOTH lists easily beats a job
    that only appears at #1 in one list.
  - Zero-score guard: BM25 candidates with score <= 0.0 are excluded from
    BM25's rank list so arbitrary non-matching docs don't earn free RRF points.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from talentgraph_rag.data.jobs_dataset import JobPosting
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.vector_retriever import RetrievalResult, VectorRetriever


@dataclass
class HybridResult:
    """Fused result carrying full provenance from both underlying retrievers."""

    job: JobPosting
    rrf_score: float
    rank: int
    vector_rank: Optional[int]
    vector_score: Optional[float]
    bm25_rank: Optional[int]
    bm25_score: Optional[float]


def reciprocal_rank_fusion(
    vector_results: List[RetrievalResult],
    bm25_results: List[RetrievalResult],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> List[HybridResult]:
    """
    Merges two ranked result lists using weighted Reciprocal Rank Fusion (RRF).

    Only BM25 results with score > 0.0 contribute a BM25 rank so non-matching
    documents with score == 0.0 do not receive arbitrary positional credit.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")

    fused: Dict[str, Dict] = {}

    for res in vector_results:
        jid = res.job.job_id
        entry = fused.setdefault(
            jid,
            {
                "job": res.job,
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["vector_rank"] = res.rank
        entry["vector_score"] = res.score
        entry["rrf_score"] += vector_weight / (rrf_k + res.rank)

    # Re-assign dense 1-based ranks among BM25 hits with actual keyword overlap
    valid_bm25 = [res for res in bm25_results if res.score > 0.0]
    for effective_rank, res in enumerate(valid_bm25, start=1):
        jid = res.job.job_id
        entry = fused.setdefault(
            jid,
            {
                "job": res.job,
                "rrf_score": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["bm25_rank"] = effective_rank
        entry["bm25_score"] = res.score
        entry["rrf_score"] += bm25_weight / (rrf_k + effective_rank)

    ranked_entries = sorted(
        fused.values(),
        key=lambda item: (
            item["rrf_score"],
            item["vector_score"] if item["vector_score"] is not None else -1.0,
            item["bm25_score"] if item["bm25_score"] is not None else 0.0,
        ),
        reverse=True,
    )

    return [
        HybridResult(
            job=item["job"],
            rrf_score=float(item["rrf_score"]),
            rank=rank,
            vector_rank=item["vector_rank"],
            vector_score=item["vector_score"],
            bm25_rank=item["bm25_rank"],
            bm25_score=item["bm25_score"],
        )
        for rank, item in enumerate(ranked_entries, start=1)
    ]


class HybridRetriever:
    """Runs Vector Search + BM25 in parallel and fuses them with RRF."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.vector = vector_retriever
        self.bm25 = bm25_retriever
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
        allowed_job_ids: Optional[Set[str]] = None,
    ) -> List[HybridResult]:
        """
        Retrieves candidate_k results from each retriever and fuses with RRF.

        Fetching more candidates than top_k (default: max(top_k * 3, 15)) ensures
        documents ranked #6-#10 in one retriever can still rise into the fused top-K.
        When `allowed_job_ids` is set, both retrievers pre-filter before ranking.
        """
        if not query.strip() or top_k <= 0:
            return []

        pool_k = candidate_k if candidate_k is not None else max(top_k * 3, 15)
        vec_hits = self.vector.search(query, top_k=pool_k, allowed_job_ids=allowed_job_ids)
        bm25_hits = self.bm25.search(query, top_k=pool_k, allowed_job_ids=allowed_job_ids)

        fused = reciprocal_rank_fusion(
            vector_results=vec_hits,
            bm25_results=bm25_hits,
            rrf_k=self.rrf_k,
            vector_weight=self.vector_weight,
            bm25_weight=self.bm25_weight,
        )
        return fused[:top_k]
