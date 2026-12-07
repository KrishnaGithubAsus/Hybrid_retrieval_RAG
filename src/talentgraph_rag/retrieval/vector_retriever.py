"""
vector_retriever.py
-------------------
Step 1 Baseline: Pure Dense Vector Retrieval (Semantic Search).

Uses HuggingFace `tokenizers` + `onnxruntime` + `numpy` to run the exact
`sentence-transformers/all-MiniLM-L6-v2` model locally without PyTorch
(avoiding Windows Application Control blocks on torch_python.dll).
"""

from dataclasses import dataclass
from typing import List, Optional, Set

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from talentgraph_rag.data.jobs_dataset import JobPosting


DEFAULT_EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 256


@dataclass
class RetrievalResult:
    """A retrieved job posting along with its rank, score, and retriever tag."""

    job: JobPosting
    score: float
    rank: int
    method: str


class ONNXTextEmbedder:
    """
    Runs `all-MiniLM-L6-v2` via ONNX Runtime with mean pooling + L2 normalization.
    Produces the exact same 384-d unit embeddings as SentenceTransformer.
    """

    def __init__(self, repo_id: str = DEFAULT_EMBED_REPO, max_length: int = MAX_SEQ_LENGTH):
        self.repo_id = repo_id
        self.max_length = max_length

        tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of strings into L2-normalized float32 embeddings (N, 384)."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            ort_inputs["token_type_ids"] = np.array(
                [enc.type_ids for enc in encodings], dtype=np.int64
            )

        last_hidden_state = self.session.run(None, ort_inputs)[0]  # (N, seq_len, 384)

        # Attention-masked mean pooling (ignores [PAD] tokens)
        mask_expanded = attention_mask[:, :, None].astype(np.float32)
        summed = (last_hidden_state * mask_expanded).sum(axis=1)
        counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        # L2 normalize so dot product == cosine similarity
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        return normalized.astype(np.float32)


class VectorRetriever:
    """
    Pure dense vector retriever using L2-normalized embeddings and cosine similarity.

    Because embeddings are unit-length (||v|| = 1), cosine similarity simplifies to
    a single matrix-vector dot product:
        scores = doc_matrix @ query_vec
    """

    def __init__(self, model_name: str = DEFAULT_EMBED_REPO):
        self.model_name = model_name
        self.embedder = ONNXTextEmbedder(repo_id=model_name)
        self.jobs: List[JobPosting] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def index(self, jobs: List[JobPosting]) -> None:
        """Encodes all job postings into normalized 384-d float32 vectors."""
        self.jobs = list(jobs)
        if not self.jobs:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            return

        texts = [job.to_document_text() for job in self.jobs]
        self.embeddings = self.embedder.encode(texts)

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_job_ids: Optional[Set[str]] = None,
    ) -> List[RetrievalResult]:
        """Returns the top-K most semantically similar jobs (optionally pre-filtered)."""
        if not self.jobs or not query.strip() or top_k <= 0:
            return []

        if allowed_job_ids is not None:
            valid_indices = [
                idx for idx, job in enumerate(self.jobs) if job.job_id in allowed_job_ids
            ]
            if not valid_indices:
                return []
            sub_matrix = self.embeddings[valid_indices]
            query_vec = self.embedder.encode([query])[0]
            sub_scores = sub_matrix @ query_vec
            k = min(top_k, len(valid_indices))
            top_sub = np.argsort(sub_scores)[::-1][:k]
            return [
                RetrievalResult(
                    job=self.jobs[valid_indices[s_idx]],
                    score=float(sub_scores[s_idx]),
                    rank=rank,
                    method="vector",
                )
                for rank, s_idx in enumerate(top_sub, start=1)
            ]

        query_vec = self.embedder.encode([query])[0]
        scores = self.embeddings @ query_vec
        k = min(top_k, len(self.jobs))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            RetrievalResult(
                job=self.jobs[idx],
                score=float(scores[idx]),
                rank=rank,
                method="vector",
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]
