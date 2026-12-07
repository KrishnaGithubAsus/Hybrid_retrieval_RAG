"""
retrieval_engine.py
-------------------
Step 7 Deliverable: Unified Advanced Hybrid Retrieval Engine.

Orchestrates the full RAG retrieval pipeline and compares all 4 required
strategies side-by-side under identical metadata filters and timing instrumentation:
  1. Vector-Only Retrieval
  2. BM25-Only Retrieval
  3. Hybrid Retrieval (RRF)
  4. Hybrid Retrieval + Cross-Encoder Reranking

Also supports optional Step 6 Query Intelligence (preprocessing, LLM rewriting,
Multi-Query RRF, and HyDE) and grounded LLM answering via local Ollama.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

from talentgraph_rag.data.jobs_dataset import JobPosting, get_sample_jobs
from talentgraph_rag.query.ollama_client import OllamaClient
from talentgraph_rag.query.query_processor import (
    QueryIntelligence,
    hyde_vector_search,
    multi_query_hybrid_rerank,
    preprocess_query,
)
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever
from talentgraph_rag.retrieval.hybrid_retriever import HybridResult, HybridRetriever
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter, allowed_ids_for_filter
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker, HybridRerankPipeline, RerankedResult
from talentgraph_rag.retrieval.vector_retriever import RetrievalResult, VectorRetriever


@dataclass
class ComparisonReport:
    """Side-by-side retrieval output and latency metrics across all 4 modes."""

    query: str
    effective_query: str
    multi_queries: List[str]
    filter_summary: str
    matching_pool_size: int
    vector_results: List[RetrievalResult]
    bm25_results: List[RetrievalResult]
    hybrid_results: List[HybridResult]
    rerank_results: List[RerankedResult]
    hyde_results: List[RetrievalResult] = field(default_factory=list)
    latencies_ms: Dict[str, float] = field(default_factory=dict)


class AdvancedRetrievalEngine:
    """
    Production-style retrieval engine supporting side-by-side comparison of:
      - Vector-only
      - BM25-only
      - Hybrid (Vector + BM25 via RRF)
      - Hybrid + Cross-Encoder Reranking
    """

    def __init__(
        self,
        jobs: Optional[List[JobPosting]] = None,
        vector_retriever: Optional[VectorRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        llm_client: Optional[OllamaClient] = None,
        rrf_k: int = 60,
    ):
        self.jobs = list(jobs) if jobs is not None else get_sample_jobs()
        self.vector = vector_retriever or VectorRetriever()
        self.bm25 = bm25_retriever or BM25Retriever(k1=1.5, b=0.75)
        self.reranker = reranker or CrossEncoderReranker()
        self.llm = llm_client or OllamaClient()
        self.qi = QueryIntelligence(llm=self.llm)

        if not self.vector.jobs:
            self.vector.index(self.jobs)
        if not self.bm25.jobs:
            self.bm25.index(self.jobs)

        self.hybrid = HybridRetriever(self.vector, self.bm25, rrf_k=rrf_k)
        self.rerank_pipeline = HybridRerankPipeline(self.hybrid, self.reranker)

    def compare(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[MetadataFilter] = None,
        use_preprocess: bool = True,
        use_query_rewrite: bool = False,
        use_multi_query: bool = False,
        use_hyde: bool = False,
        candidate_k: int = 12,
    ) -> ComparisonReport:
        """
        Runs all 4 retrieval modes on `query` (optionally pre-filtered and/or
        enhanced with Step 6 Query Intelligence) and records per-mode latencies.
        """
        allowed_ids = allowed_ids_for_filter(self.jobs, metadata_filter)
        pool_size = len(allowed_ids) if allowed_ids is not None else len(self.jobs)
        latencies: Dict[str, float] = {}

        t_q0 = time.perf_counter()
        cleaned_query = preprocess_query(query) if use_preprocess else query.strip()
        effective_query = cleaned_query
        multi_queries: List[str] = [cleaned_query]

        if use_multi_query:
            multi_queries = self.qi.generate_multi_queries(query, n=3)
            # Use the anchored rewritten query (if generated) for Cross-Encoder scoring
            effective_query = multi_queries[1] if len(multi_queries) > 1 else cleaned_query
        elif use_query_rewrite:
            effective_query = self.qi.rewrite_query(query)
            multi_queries = [effective_query]

        latencies["query_intel_ms"] = (time.perf_counter() - t_q0) * 1000.0

        # 1. Vector-only
        t0 = time.perf_counter()
        vector_results = self.vector.search(
            effective_query, top_k=top_k, allowed_job_ids=allowed_ids
        )
        latencies["vector_ms"] = (time.perf_counter() - t0) * 1000.0

        # 2. BM25-only
        t0 = time.perf_counter()
        bm25_results = self.bm25.search(
            effective_query, top_k=top_k, allowed_job_ids=allowed_ids
        )
        latencies["bm25_ms"] = (time.perf_counter() - t0) * 1000.0

        # 3. Hybrid (RRF)
        t0 = time.perf_counter()
        hybrid_results = self.hybrid.search(
            effective_query,
            top_k=top_k,
            candidate_k=max(candidate_k, len(self.jobs)),
            allowed_job_ids=allowed_ids,
        )
        latencies["hybrid_ms"] = (time.perf_counter() - t0) * 1000.0

        # 4. Hybrid + Cross-Encoder Reranking
        t0 = time.perf_counter()
        if use_multi_query:
            rerank_results = multi_query_hybrid_rerank(
                queries=multi_queries,
                rerank_query=effective_query,
                hybrid=self.hybrid,
                reranker=self.reranker,
                top_k=top_k,
                candidate_k=candidate_k,
                allowed_job_ids=allowed_ids,
            )
        else:
            rerank_results = self.rerank_pipeline.search(
                effective_query,
                top_k=top_k,
                candidate_k=candidate_k,
                allowed_job_ids=allowed_ids,
            )
        latencies["hybrid_rerank_ms"] = (time.perf_counter() - t0) * 1000.0

        hyde_results: List[RetrievalResult] = []
        if use_hyde:
            t0 = time.perf_counter()
            hypo_doc = self.qi.generate_hypothetical_job(query)
            hyde_results = hyde_vector_search(
                self.vector, hypo_doc, top_k=top_k, allowed_job_ids=allowed_ids
            )
            latencies["hyde_ms"] = (time.perf_counter() - t0) * 1000.0

        return ComparisonReport(
            query=query,
            effective_query=effective_query,
            multi_queries=multi_queries,
            filter_summary=metadata_filter.describe() if metadata_filter else "No filters (all jobs)",
            matching_pool_size=pool_size,
            vector_results=vector_results,
            bm25_results=bm25_results,
            hybrid_results=hybrid_results,
            rerank_results=rerank_results,
            hyde_results=hyde_results,
            latencies_ms=latencies,
        )

    def answer_with_rag(
        self,
        query: str,
        rerank_results: List[RerankedResult],
    ) -> Tuple[str, float]:
        """
        Generates a grounded candidate recommendation from the top reranked jobs
        using local Ollama, returning (answer_text, latency_ms).
        """
        if not rerank_results:
            return "No matching job postings met your search and filter criteria.", 0.0

        context_blocks = []
        for res in rerank_results:
            context_blocks.append(
                f"[{res.job.job_id}] (Relevance prob={res.probability:.2f})\n"
                f"{res.job.to_document_text()}"
            )
        context_text = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are TalentGraph's career search assistant. Recommend the best matching jobs "
            "ONLY using the provided job postings. Always cite exact job IDs like [JOB-001], "
            "titles, salaries, experience requirements, and matching skills. Never invent jobs."
        )
        user_prompt = (
            f"Candidate Query: {query}\n\n"
            f"Top Retrieved Jobs:\n{context_text}\n\n"
            "Provide a concise recommendation highlighting the top 2-3 best matches and why each fits."
        )

        t0 = time.perf_counter()
        try:
            reply = self.llm.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
        except Exception as err:
            reply = f"(Ollama unavailable: {err})"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return reply, elapsed_ms
