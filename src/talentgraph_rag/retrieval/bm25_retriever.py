"""
bm25_retriever.py
-----------------
Step 2: Okapi BM25 Keyword (Lexical) Retriever implemented from scratch.

Why build BM25 from scratch?
Because understanding the 3 levers of BM25 is essential for RAG interviews:
  1. IDF (Inverse Document Frequency): rare terms like 'XGBoost' or 'dbt'
     carry far more weight than common words like 'Python' or 'engineer'.
  2. TF Saturation (k1): repeating a keyword 10 times does NOT give 10x score;
     marginal gain flattens out after a few occurrences.
  3. Length Normalization (b): prevents long verbose job descriptions from
     unfairly beating concise, targeted postings.
"""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Optional, Set, Tuple

from talentgraph_rag.data.jobs_dataset import JobPosting
from talentgraph_rag.retrieval.vector_retriever import RetrievalResult


STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "that", "the", "to",
    "with", "will", "you", "your",
})

# Matches alphanumeric tokens plus technical symbols like c++, c#, scikit-learn
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\+\+|#[a-z0-9]*|(?:[-.][a-z0-9]+)*)")


def tokenize_lexical(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Lowercases and extracts lexical tokens while preserving technical terms
    like 'c++', 'scikit-learn', 'sub-10ms', and 'job-001'.
    """
    tokens = TOKEN_PATTERN.findall(text.lower())
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return tokens


@dataclass
class TermContribution:
    """Breakdown of a single query term's contribution to a document's BM25 score."""

    term: str
    tf: int
    idf: float
    term_score: float


class BM25Retriever:
    """
    Okapi BM25 retriever from scratch.

    Score formula for document D and query Q:
        BM25(D, Q) = sum_{t in Q} IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |D| / avgdl))

    Uses the non-negative Lucene-style IDF variant:
        IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
    so even terms present in >50% of a small corpus stay >= 0.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = True):
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords

        self.jobs: List[JobPosting] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_term_freqs: List[Counter] = []
        self.doc_lengths: List[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf_map: Dict[str, float] = {}

    def index(self, jobs: List[JobPosting]) -> None:
        """Builds the inverted document frequencies and per-doc term frequencies."""
        self.jobs = list(jobs)
        self.doc_tokens = []
        self.doc_term_freqs = []
        self.doc_lengths = []
        self.doc_freqs = {}
        self.idf_map = {}

        if not self.jobs:
            self.avgdl = 0.0
            return

        for job in self.jobs:
            tokens = tokenize_lexical(
                job.to_document_text(), remove_stopwords=self.remove_stopwords
            )
            tf = Counter(tokens)
            self.doc_tokens.append(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf.keys():
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        n_docs = len(self.jobs)
        self.avgdl = sum(self.doc_lengths) / n_docs

        for term, df in self.doc_freqs.items():
            # Non-negative BM25 IDF (standard in Lucene / Elasticsearch / rank_bm25 variants)
            self.idf_map[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score_document(self, doc_idx: int, query_tokens: List[str]) -> Tuple[float, List[TermContribution]]:
        """Computes total BM25 score and per-term breakdown for one document."""
        tf_counter = self.doc_term_freqs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        norm_factor = 1.0 - self.b + self.b * (doc_len / self.avgdl) if self.avgdl > 0 else 1.0

        total_score = 0.0
        breakdown: List[TermContribution] = []

        for term in query_tokens:
            idf = self.idf_map.get(term, 0.0)
            tf = tf_counter.get(term, 0)
            if tf == 0 or idf == 0.0:
                continue

            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * norm_factor
            term_score = idf * (numerator / denominator)
            total_score += term_score
            breakdown.append(TermContribution(term=term, tf=tf, idf=idf, term_score=term_score))

        return total_score, breakdown

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_job_ids: Optional[Set[str]] = None,
    ) -> List[RetrievalResult]:
        """
        Ranks jobs by BM25 keyword relevance (optionally pre-filtered).

        Note: Pre-filtering reuses global corpus IDF & avgdl so keyword rarity
        remains calibrated without rebuilding the inverted index per query.
        """
        if not self.jobs or not query.strip() or top_k <= 0:
            return []

        query_tokens = tokenize_lexical(query, remove_stopwords=self.remove_stopwords)
        if not query_tokens:
            return []

        scored: List[Tuple[int, float]] = []
        for idx, job in enumerate(self.jobs):
            if allowed_job_ids is not None and job.job_id not in allowed_job_ids:
                continue
            score, _ = self.score_document(idx, query_tokens)
            scored.append((idx, score))

        if not scored:
            return []

        scored.sort(key=lambda item: item[1], reverse=True)
        k = min(top_k, len(scored))

        return [
            RetrievalResult(
                job=self.jobs[idx],
                score=float(score),
                rank=rank,
                method="bm25",
            )
            for rank, (idx, score) in enumerate(scored[:k], start=1)
        ]

    def explain(self, query: str, top_k: int = 3) -> List[Tuple[RetrievalResult, List[TermContribution]]]:
        """Returns top-K results paired with per-term TF/IDF contributions for learning."""
        query_tokens = tokenize_lexical(query, remove_stopwords=self.remove_stopwords)
        scored = []
        for idx in range(len(self.jobs)):
            score, breakdown = self.score_document(idx, query_tokens)
            scored.append((idx, score, breakdown))

        scored.sort(key=lambda item: item[1], reverse=True)
        k = min(top_k, len(scored))

        explained = []
        for rank, (idx, score, breakdown) in enumerate(scored[:k], start=1):
            result = RetrievalResult(job=self.jobs[idx], score=float(score), rank=rank, method="bm25")
            explained.append((result, breakdown))
        return explained
