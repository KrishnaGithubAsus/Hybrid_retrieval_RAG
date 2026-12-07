"""
tests/test_retrieval_engine.py
------------------------------
Fast offline pytest suite covering every component of the retrieval pipeline:
  - Dataset integrity & document formatting
  - Okapi BM25 tokenization, TF saturation, IDF ordering, and pre-filtering
  - Reciprocal Rank Fusion (RRF) math & zero-score BM25 guard
  - MetadataFilter matching & pre-filtering vs post-filtering recall
  - Query preprocessing, LLM rewrite term extraction, and multi-query RRF
  - IR evaluation metrics (Precision@K, Recall@K, MRR, nDCG@K)
  - End-to-end AdvancedRetrievalEngine comparison with deterministic fake models
"""

import numpy as np

from talentgraph_rag.data.jobs_dataset import JobPosting, get_sample_jobs
from talentgraph_rag.engine.evaluate_retrieval import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from talentgraph_rag.engine.retrieval_engine import AdvancedRetrievalEngine
from talentgraph_rag.query.query_processor import QueryIntelligence, fuse_multiple_hybrid_lists, preprocess_query
from talentgraph_rag.retrieval.bm25_retriever import BM25Retriever, tokenize_lexical
from talentgraph_rag.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter, allowed_ids_for_filter, matches_filter
from talentgraph_rag.retrieval.reranker import CrossEncoderReranker
from talentgraph_rag.retrieval.vector_retriever import RetrievalResult, VectorRetriever


class FakeEmbedder:
    """Deterministic lightweight embedder for fast offline tests."""

    def encode(self, texts):
        vecs = []
        for text in texts:
            t = text.lower()
            v = np.array(
                [
                    1.0 if ("gradient" in t or "boosting" in t or "xgboost" in t or "lightgbm" in t) else 0.0,
                    1.0 if ("cuda" in t or "gpu" in t or "graphics" in t) else 0.0,
                    1.0 if ("dbt" in t or "snowflake" in t) else 0.0,
                    1.0 if "python" in t else 0.0,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
        return np.vstack(vecs)


class FakeReranker(CrossEncoderReranker):
    """Lightweight deterministic Cross-Encoder stand-in for offline tests."""

    def __init__(self):
        pass

    def score_pairs(self, query, documents):
        q_tokens = set(tokenize_lexical(query))
        scores = []
        for doc in documents:
            d_tokens = set(tokenize_lexical(doc))
            overlap = len(q_tokens & d_tokens)
            scores.append(float(overlap * 2.0 - 1.0))
        return np.array(scores, dtype=np.float32)


class FakeLLM:
    """Offline mock OllamaClient."""

    def __init__(self, reply_map=None):
        self.model = "fake-local-llm"
        self.reply_map = reply_map or {}

    def is_available(self):
        return True

    def chat(self, messages, temperature=0.2):
        prompt = messages[-1]["content"]
        for key, val in self.reply_map.items():
            if key in prompt:
                return val
        return "XGBoost, LightGBM, CatBoost"


def _make_offline_vector(jobs):
    vr = VectorRetriever.__new__(VectorRetriever)
    vr.model_name = "fake-embed"
    vr.embedder = FakeEmbedder()
    vr.jobs = []
    vr.embeddings = np.empty((0, 0), dtype=np.float32)
    vr.index(jobs)
    return vr


def test_dataset_has_expected_gradient_boosting_cases():
    jobs = get_sample_jobs()
    titles = {j.title for j in jobs}
    assert len(jobs) == 15
    assert {"XGBoost Developer", "LightGBM Engineer", "Machine Learning Engineer", "Python Developer"} <= titles


def test_bm25_preserves_technical_tokens_and_idf_ordering():
    tokens = tokenize_lexical("Experience with C++, Scikit-learn, and XGBoost!")
    assert "c++" in tokens
    assert "scikit-learn" in tokens
    assert "xgboost" in tokens

    bm25 = BM25Retriever()
    bm25.index(get_sample_jobs())
    assert bm25.idf_map["dbt"] > bm25.idf_map["python"]
    hits = bm25.search("dbt Snowflake", top_k=3)
    assert hits[0].job.job_id == "JOB-011"
    assert hits[1].score == 0.0


def test_bm25_tf_saturation_is_sublinear():
    j1 = JobPosting("J1", "XGBoost Dev", "A", "NY", True, 100, 120, 2, ["XGBoost"], "XGBoost role")
    j2 = JobPosting("J2", "XGBoost Dev", "A", "NY", True, 100, 120, 2, ["XGBoost"], "XGBoost " * 10)
    bm25 = BM25Retriever(k1=1.5, b=0.0)
    bm25.index([j1, j2])
    s1, _ = bm25.score_document(0, ["xgboost"])
    s2, _ = bm25.score_document(1, ["xgboost"])
    assert s2 > s1
    assert s2 < s1 * 2.0  # 10x term repetition gives far less than 2x score


def test_rrf_excludes_zero_score_bm25_and_rewards_consensus():
    jobs = get_sample_jobs()[:3]
    vec = [
        RetrievalResult(jobs[0], 0.9, 1, "vector"),
        RetrievalResult(jobs[1], 0.8, 2, "vector"),
        RetrievalResult(jobs[2], 0.7, 3, "vector"),
    ]
    bm25 = [
        RetrievalResult(jobs[1], 5.0, 1, "bm25"),
        RetrievalResult(jobs[0], 0.0, 2, "bm25"),  # Should NOT earn rank credit
    ]
    fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60)
    assert fused[0].job.job_id == jobs[1].job_id
    job0_res = next(r for r in fused if r.job.job_id == jobs[0].job_id)
    assert job0_res.bm25_rank is None
    assert abs(job0_res.rrf_score - (1.0 / 61.0)) < 1e-9


def test_metadata_prefilter_recovers_remote_gradient_boosting_jobs():
    jobs = get_sample_jobs()
    flt = MetadataFilter(remote_only=True, max_experience=3, min_salary=145000)
    allowed = allowed_ids_for_filter(jobs, flt)
    assert allowed is not None
    assert "JOB-001" in allowed
    assert "JOB-003" in allowed
    assert "JOB-005" not in allowed  # requires 5y > 3y
    assert "JOB-013" not in allowed  # salary_max 130k < 145k

    bm25 = BM25Retriever()
    bm25.index(jobs)
    filtered_hits = bm25.search("XGBoost", top_k=5, allowed_job_ids=allowed)
    assert all(matches_filter(h.job, flt) for h in filtered_hits)
    assert filtered_hits[0].job.job_id == "JOB-001"


def test_query_preprocessing_and_rewrite_anchoring():
    assert preprocess_query("Find jobs requiring experience with gradient boosting.") == "gradient boosting"
    qi = QueryIntelligence(llm=FakeLLM({"Topic: gradient boosting": "Here are terms:\nXGBoost, LightGBM, CatBoost"}))
    rewritten = qi.rewrite_query("Find jobs requiring experience with gradient boosting.")
    assert rewritten.startswith("gradient boosting")
    assert "XGBoost" in rewritten
    assert "LightGBM" in rewritten
    assert "Here are" not in rewritten


def test_multi_query_fusion_and_eval_metrics():
    jobs = get_sample_jobs()
    vec = _make_offline_vector(jobs)
    bm25 = BM25Retriever()
    bm25.index(jobs)
    hyb = HybridRetriever(vec, bm25, rrf_k=60)

    list1 = hyb.search("gradient boosting", top_k=10)
    list2 = hyb.search("XGBoost SHAP credit scoring", top_k=10)
    fused = fuse_multiple_hybrid_lists([list1, list2], rrf_k=60)
    top_ids = [r.job.job_id for r in fused[:5]]
    assert "JOB-001" in top_ids
    assert "JOB-003" in top_ids

    assert precision_at_k(["A", "B", "C"], {"A", "C"}, 3) == 2 / 3
    assert recall_at_k(["A", "B", "C"], {"A", "C", "D"}, 3) == 2 / 3
    assert reciprocal_rank(["X", "A", "C"], {"A", "C"}) == 0.5
    assert abs(ndcg_at_k(["A", "C"], {"A", "C"}, 2) - 1.0) < 1e-9


def test_advanced_retrieval_engine_compare_offline():
    jobs = get_sample_jobs()
    vec = _make_offline_vector(jobs)
    bm25 = BM25Retriever()
    bm25.index(jobs)
    engine = AdvancedRetrievalEngine(
        jobs=jobs,
        vector_retriever=vec,
        bm25_retriever=bm25,
        reranker=FakeReranker(),
        llm_client=FakeLLM(),
    )
    report = engine.compare(
        "Find jobs requiring experience with gradient boosting.",
        top_k=5,
        use_query_rewrite=True,
    )
    assert len(report.vector_results) == 5
    assert len(report.bm25_results) == 5
    assert len(report.hybrid_results) == 5
    assert len(report.rerank_results) == 5
    assert report.rerank_results[0].job.job_id in {"JOB-001", "JOB-003", "JOB-005"}
