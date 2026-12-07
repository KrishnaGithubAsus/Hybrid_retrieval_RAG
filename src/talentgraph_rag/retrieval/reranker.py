"""
reranker.py
-----------
Step 4: Cross-Encoder Reranking (Stage 2 Precision Layer).

Why a Cross-Encoder after Hybrid RRF?
  - Bi-Encoder (VectorRetriever): encodes query and document SEPARATELY into
    single 384-d vectors -> super fast, but tokens never cross-attend.
  - Hybrid RRF (Stage 1): blends Vector + BM25 ranks fast, but ignores raw
    score gaps (so a tiny 0.03 BM25 match can still boost an irrelevant doc).
  - Cross-Encoder (Stage 2): encodes `[CLS] query [SEP] document [SEP]`
    TOGETHER, letting every query token attend to every document token,
    then outputs a calibrated relevance logit.

Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` via `onnxruntime` + `tokenizers`
(zero PyTorch dependency).
"""

from dataclasses import dataclass
import math
import time
from typing import List, Optional, Set, Tuple

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from talentgraph_rag.data.jobs_dataset import JobPosting
from talentgraph_rag.retrieval.hybrid_retriever import HybridResult, HybridRetriever


DEFAULT_RERANK_REPO = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_PAIR_LENGTH = 512


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping raw logits (-inf, +inf) to (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


@dataclass
class RerankedResult:
    """Stage-2 reranked job posting with full Stage-1 provenance."""

    job: JobPosting
    rerank_score: float       # Raw Cross-Encoder logit (higher = more relevant)
    probability: float        # Sigmoid(rerank_score) in (0, 1)
    rank: int                 # Final rank after reranking
    stage1_rank: int          # Rank coming out of Hybrid RRF
    rrf_score: float
    vector_rank: Optional[int]
    bm25_rank: Optional[int]


class CrossEncoderReranker:
    """
    Scores (query, document) pairs jointly with a Cross-Encoder Transformer
    running on ONNX Runtime.
    """

    def __init__(self, repo_id: str = DEFAULT_RERANK_REPO, max_length: int = MAX_PAIR_LENGTH):
        self.repo_id = repo_id
        self.max_length = max_length

        tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def score_pairs(self, query: str, documents: List[str]) -> np.ndarray:
        """Returns raw Cross-Encoder logits of shape (N,) for (query, doc) pairs."""
        if not documents:
            return np.empty((0,), dtype=np.float32)

        pairs = [(query, doc) for doc in documents]
        encodings = self.tokenizer.encode_batch(pairs)

        ort_inputs = {
            "input_ids": np.array([enc.ids for enc in encodings], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask for enc in encodings], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            ort_inputs["token_type_ids"] = np.array(
                [enc.type_ids for enc in encodings], dtype=np.int64
            )

        logits = self.session.run(None, ort_inputs)[0]  # (N, 1)
        return np.asarray(logits[:, 0], dtype=np.float32)

    def rerank(
        self,
        query: str,
        candidates: List[HybridResult],
        top_k: int = 5,
    ) -> List[RerankedResult]:
        """Reranks Stage-1 HybridResult candidates and returns the top-K."""
        if not candidates or not query.strip() or top_k <= 0:
            return []

        docs = [cand.job.to_document_text() for cand in candidates]
        logits = self.score_pairs(query, docs)

        paired = sorted(
            zip(candidates, logits.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )

        k = min(top_k, len(paired))
        return [
            RerankedResult(
                job=cand.job,
                rerank_score=float(logit),
                probability=_sigmoid(float(logit)),
                rank=rank,
                stage1_rank=cand.rank,
                rrf_score=cand.rrf_score,
                vector_rank=cand.vector_rank,
                bm25_rank=cand.bm25_rank,
            )
            for rank, (cand, logit) in enumerate(paired[:k], start=1)
        ]


class HybridRerankPipeline:
    """
    Two-stage retrieval pipeline:
      Stage 1: HybridRetriever (Vector + BM25 via RRF) retrieves top `candidate_k`.
      Stage 2: CrossEncoderReranker rescores those candidates down to `top_k`.
    """

    def __init__(self, hybrid_retriever: HybridRetriever, reranker: CrossEncoderReranker):
        self.hybrid = hybrid_retriever
        self.reranker = reranker

    def search_with_timing(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 12,
        allowed_job_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[RerankedResult], float, float]:
        """Returns (reranked_results, stage1_ms, stage2_ms)."""
        t0 = time.perf_counter()
        stage1_candidates = self.hybrid.search(
            query,
            top_k=candidate_k,
            candidate_k=max(candidate_k, len(self.hybrid.vector.jobs)),
            allowed_job_ids=allowed_job_ids,
        )
        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query, stage1_candidates, top_k=top_k)
        t2 = time.perf_counter()

        return reranked, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 12,
        allowed_job_ids: Optional[Set[str]] = None,
    ) -> List[RerankedResult]:
        """Convenience method returning only the reranked results."""
        results, _, _ = self.search_with_timing(
            query, top_k=top_k, candidate_k=candidate_k, allowed_job_ids=allowed_job_ids
        )
        return results
