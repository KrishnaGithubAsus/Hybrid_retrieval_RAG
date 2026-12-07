"""
query_processor.py
------------------
Step 6: Query Intelligence Layer (before retrieval).

Implements three progressive techniques:
  1. Query Preprocessing & Rewriting:
     - Deterministic cleanup (strips conversational filler like "Find jobs requiring...")
     - LLM Query Rewriting (expands umbrella concepts into exact frameworks/acronyms,
       e.g. "gradient boosting" -> "gradient boosting XGBoost LightGBM CatBoost")
  2. Multi-Query Retrieval:
     - Generates multiple diverse search queries and fuses all ranked lists via RRF
       so different phrasings reinforce true matches.
  3. HyDE (Hypothetical Document Embeddings):
     - Generates a short hypothetical job description snippet and embeds THAT document
       for Vector Search (bridging asymmetric query-to-doc vocabulary gaps).
"""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Set

import numpy as np

from talentgraph_rag.data.jobs_dataset import JobPosting
from talentgraph_rag.query.ollama_client import OllamaClient
from talentgraph_rag.retrieval.hybrid_retriever import HybridResult, HybridRetriever
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker, RerankedResult
from talentgraph_rag.retrieval.vector_retriever import RetrievalResult, VectorRetriever


CONVERSATIONAL_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can you\s+)?(?:find|search|show|list|get)\s+(?:me\s+)?"
    r"(?:jobs|roles|positions|openings)?\s*"
    r"(?:that\s+)?(?:(?:requiring|require|with|using|involving|for)\s+)?"
    r"(?:experience\s+(?:with|in)\s+)?",
    flags=re.IGNORECASE,
)


def preprocess_query(query: str) -> str:
    """
    Deterministic query normalization:
      - Collapses whitespace & strips trailing punctuation
      - Removes conversational wrapper phrases ("Find jobs requiring experience with...")
        so BM25 focuses on actual technical terms.
    """
    cleaned = re.sub(r"\s+", " ", query.strip()).rstrip("?.!")
    stripped = CONVERSATIONAL_PREFIX_RE.sub("", cleaned).strip()
    return stripped if len(stripped) >= 3 else cleaned


def _clean_llm_line(line: str) -> str:
    """Strips list numbers, bullets, and surrounding quotes from LLM lines."""
    text = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
    return text.strip("\"'` ")


def fuse_multiple_hybrid_lists(
    ranked_lists: List[List[HybridResult]],
    rrf_k: int = 60,
) -> List[HybridResult]:
    """
    Fuses multiple HybridResult lists (from Multi-Query retrieval) using RRF:
        MultiRRF(doc) = sum_{query_i} 1 / (k + rank_i(doc))
    """
    merged: Dict[str, Dict] = {}

    for q_results in ranked_lists:
        for res in q_results:
            jid = res.job.job_id
            entry = merged.setdefault(
                jid,
                {
                    "job": res.job,
                    "rrf_score": 0.0,
                    "best_vec_rank": res.vector_rank,
                    "best_vec_score": res.vector_score,
                    "best_bm25_rank": res.bm25_rank,
                    "best_bm25_score": res.bm25_score,
                },
            )
            entry["rrf_score"] += 1.0 / (rrf_k + res.rank)
            if res.vector_rank is not None and (
                entry["best_vec_rank"] is None or res.vector_rank < entry["best_vec_rank"]
            ):
                entry["best_vec_rank"] = res.vector_rank
                entry["best_vec_score"] = res.vector_score
            if res.bm25_rank is not None and (
                entry["best_bm25_rank"] is None or res.bm25_rank < entry["best_bm25_rank"]
            ):
                entry["best_bm25_rank"] = res.bm25_rank
                entry["best_bm25_score"] = res.bm25_score

    ordered = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    return [
        HybridResult(
            job=item["job"],
            rrf_score=float(item["rrf_score"]),
            rank=rank,
            vector_rank=item["best_vec_rank"],
            vector_score=item["best_vec_score"],
            bm25_rank=item["best_bm25_rank"],
            bm25_score=item["best_bm25_score"],
        )
        for rank, item in enumerate(ordered, start=1)
    ]


@dataclass
class QueryExpansionOutput:
    """Traceable record of how a user query was transformed before retrieval."""

    original_query: str
    preprocessed_query: str
    rewritten_query: str
    multi_queries: List[str]
    hypothetical_doc: str
    used_llm: bool


class QueryIntelligence:
    """
    Uses a local Ollama model (with deterministic fallbacks) to rewrite queries,
    generate multi-query variants, and produce HyDE hypothetical job snippets.
    """

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm or OllamaClient()

    def rewrite_query(self, query: str) -> str:
        """
        Preprocesses `query` and appends 3-5 exact technical frameworks/acronyms
        suggested by the local LLM—always preserving the core user terms so a
        small LLM preamble or drift can never erase the original query.
        """
        base = preprocess_query(query)
        prompt = (
            "List 3 to 5 exact software libraries, frameworks, or acronyms closely related to the topic.\n"
            "Example 1: container orchestration -> Kubernetes, Docker, Helm\n"
            "Example 2: cloud data warehousing -> Snowflake, BigQuery, dbt\n"
            f"Topic: {base}\n"
            "Reply with ONLY a comma-separated list of terms:"
        )
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": "Output ONLY comma-separated technical tool names."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            terms = self._extract_comma_terms(raw, base=base, max_terms=5)
            if terms:
                return f"{base} {' '.join(terms)}"
        except Exception:
            pass
        return base

    @staticmethod
    def _extract_comma_terms(raw: str, base: str, max_terms: int = 5) -> List[str]:
        """Extracts clean tool/keyword terms while ignoring chat preambles."""
        if not raw:
            return []
        candidate_lines = [
            ln.strip()
            for ln in raw.splitlines()
            if ln.strip()
            and not ln.strip().lower().startswith(("here ", "sure", "note:", "topic:", "output:"))
            and not ln.strip().endswith(":")
        ]
        if not candidate_lines:
            return []
        line = candidate_lines[-1]
        if "->" in line:
            line = line.split("->", 1)[1]
        base_lower = base.lower()
        terms: List[str] = []
        seen = set()
        for piece in re.split(r"[,;]+", line):
            term = _clean_llm_line(piece)
            if (
                term
                and 1 <= len(term.split()) <= 3
                and term.lower() not in base_lower
                and term.lower() not in seen
            ):
                seen.add(term.lower())
                terms.append(term)
            if len(terms) >= max_terms:
                break
        return terms

    def generate_multi_queries(self, query: str, n: int = 3) -> List[str]:
        """
        Generates diverse search queries anchored by the preprocessed query and
        the LLM-expanded rewrite (preserving exact user terms + framework names).
        """
        base = preprocess_query(query)
        queries = [base]

        rewritten = self.rewrite_query(query)
        if rewritten.lower() != base.lower():
            queries.append(rewritten)

        prompt = (
            f"Generate {n} short keyword search queries (3 to 7 words each) for the topic below.\n"
            "Each query should target specific tools, frameworks, or job titles.\n\n"
            "Example:\n"
            "Topic: container orchestration\n"
            "Kubernetes cluster engineer\n"
            "Docker Helm EKS Terraform\n"
            "cloud native platform MLOps\n\n"
            f"Topic: {base}\n"
        )
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": "Output ONLY short search queries, one per line. No numbering."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            for line in raw.splitlines():
                cleaned = _clean_llm_line(line)
                if (
                    cleaned
                    and 2 <= len(cleaned.split()) <= 10
                    and not cleaned.lower().startswith(("here ", "sure", "topic:", "example"))
                    and not cleaned.endswith(":")
                    and cleaned.lower() not in {q.lower() for q in queries}
                ):
                    queries.append(cleaned)
                if len(queries) >= n + 1:
                    break
        except Exception:
            pass

        return queries

    def generate_hypothetical_job(self, query: str) -> str:
        """
        HyDE: Generates a short hypothetical job posting snippet that would satisfy
        the user's query, so Vector Search embeds a document-like text instead of a question.
        """
        prompt = (
            "Write a realistic 3-sentence job posting excerpt (Title, Skills, Description) "
            "for a role that ideally matches this candidate request. Include specific tools and "
            "technical terms.\n"
            "Rules: Output ONLY the job posting excerpt. No preamble.\n\n"
            f"Candidate request: {query}"
        )
        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": "You write concise, realistic technical job descriptions."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            if raw:
                return raw.strip()
        except Exception:
            pass
        return query


def hyde_vector_search(
    vector_retriever: VectorRetriever,
    hypothetical_doc: str,
    top_k: int = 5,
    allowed_job_ids: Optional[Set[str]] = None,
) -> List[RetrievalResult]:
    """
    Runs dense Vector Search using the embedding of a HyDE hypothetical document
    rather than the raw user query.
    """
    results = vector_retriever.search(
        hypothetical_doc,
        top_k=top_k,
        allowed_job_ids=allowed_job_ids,
    )
    return [
        RetrievalResult(
            job=res.job,
            score=res.score,
            rank=res.rank,
            method="hyde_vector",
        )
        for res in results
    ]


def multi_query_hybrid_rerank(
    queries: List[str],
    rerank_query: str,
    hybrid: HybridRetriever,
    reranker: CrossEncoderReranker,
    top_k: int = 5,
    candidate_k: int = 12,
    allowed_job_ids: Optional[Set[str]] = None,
) -> List[RerankedResult]:
    """
    Full Step 6 + Stage 2 Pipeline:
      1. Run Hybrid RRF for each query in `queries`
      2. Fuse all query result lists via Multi-Query RRF
      3. Rerank top `candidate_k` with the Cross-Encoder using `rerank_query`
    """
    pool_size = max(candidate_k, len(hybrid.vector.jobs))
    per_query_lists = [
        hybrid.search(q, top_k=pool_size, candidate_k=pool_size, allowed_job_ids=allowed_job_ids)
        for q in queries
        if q.strip()
    ]
    if not per_query_lists:
        return []

    fused_candidates = fuse_multiple_hybrid_lists(per_query_lists, rrf_k=hybrid.rrf_k)
    return reranker.rerank(rerank_query, fused_candidates[:candidate_k], top_k=top_k)
