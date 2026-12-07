"""
jobs_dataset.py
---------------
Curated TalentGraph job-listings dataset designed to expose real-world
retrieval trade-offs across:
  - Semantic similarity (Vector search)
  - Exact technical terms & acronyms (BM25 keyword search)
  - Hybrid fusion (RRF) & Cross-Encoder reranking
  - Structured metadata filtering (location, salary, experience, remote)
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class JobPosting:
    """A single job posting with unstructured text and structured metadata."""

    job_id: str
    title: str
    company: str
    location: str
    remote: bool
    salary_min: int  # Annual USD
    salary_max: int  # Annual USD
    experience_years: int  # Minimum required years
    skills: List[str] = field(default_factory=list)
    description: str = ""

    def to_document_text(self) -> str:
        """
        Formats the job posting into the searchable text representation
        indexed by both vector embeddings and BM25.
        """
        skills_str = ", ".join(self.skills)
        work_mode = "Remote" if self.remote else "On-site / Hybrid"
        return (
            f"Title: {self.title}\n"
            f"Company: {self.company}\n"
            f"Location: {self.location} ({work_mode})\n"
            f"Experience Required: {self.experience_years}+ years\n"
            f"Salary Range: ${self.salary_min:,} - ${self.salary_max:,}\n"
            f"Skills: {skills_str}\n"
            f"Description: {self.description}"
        )


def get_sample_jobs() -> List[JobPosting]:
    """Returns 15 realistic job postings covering ML, Data, and Backend roles."""
    return [
        JobPosting(
            job_id="JOB-001",
            title="XGBoost Developer",
            company="FinRisk Analytics",
            location="New York, NY",
            remote=True,
            salary_min=145000,
            salary_max=180000,
            experience_years=3,
            skills=["XGBoost", "Python", "SHAP", "Scikit-learn", "SQL", "Tabular ML"],
            description=(
                "Build high-precision credit scoring and fraud risk models on large "
                "tabular datasets. You will own feature engineering, Optuna hyperparameter "
                "tuning, SHAP explainability, and low-latency XGBoost inference pipelines."
            ),
        ),
        JobPosting(
            job_id="JOB-002",
            title="LightGBM Engineer",
            company="AdScale Velocity",
            location="San Francisco, CA",
            remote=False,
            salary_min=160000,
            salary_max=205000,
            experience_years=4,
            skills=["LightGBM", "Python", "Ranking", "CTR Prediction", "Feature Stores"],
            description=(
                "Design real-time click-through-rate (CTR) and ad-ranking predictors "
                "using histogram-based tree learners in LightGBM. Optimize leaf-wise "
                "tree growth and categorical split handling for sub-10ms bidding SLAs."
            ),
        ),
        JobPosting(
            job_id="JOB-003",
            title="Machine Learning Engineer",
            company="PulseHealth AI",
            location="Boston, MA",
            remote=True,
            salary_min=150000,
            salary_max=190000,
            experience_years=3,
            skills=["Gradient Boosting", "PyTorch", "Scikit-learn", "MLflow", "Docker"],
            description=(
                "Develop clinical risk stratification models combining gradient boosting "
                "ensembles with deep neural networks. Collaborate with clinicians to deploy "
                "calibrated, auditable models into hospital workflows."
            ),
        ),
        JobPosting(
            job_id="JOB-004",
            title="Python Developer",
            company="CloudCart Commerce",
            location="Austin, TX",
            remote=True,
            salary_min=115000,
            salary_max=145000,
            experience_years=2,
            skills=["Python", "FastAPI", "PostgreSQL", "Redis", "Docker"],
            description=(
                "Build scalable backend microservices, REST APIs, and asynchronous order "
                "processing workers. Improve database query performance and write clean "
                "pytest suites for high-throughput e-commerce services."
            ),
        ),
        JobPosting(
            job_id="JOB-005",
            title="Senior CatBoost & Tabular ML Scientist",
            company="InsureLogic",
            location="Chicago, IL",
            remote=True,
            salary_min=165000,
            salary_max=210000,
            experience_years=5,
            skills=["CatBoost", "Gradient Boosting", "XGBoost", "Python", "Bayesian Optimization"],
            description=(
                "Lead actuarial pricing models using gradient boosted decision trees "
                "(CatBoost and XGBoost) over high-cardinality insurance claims data."
            ),
        ),
        JobPosting(
            job_id="JOB-006",
            title="CUDA Systems & Kernel Engineer",
            company="TensorForge Labs",
            location="Santa Clara, CA",
            remote=False,
            salary_min=190000,
            salary_max=250000,
            experience_years=5,
            skills=["CUDA", "C++", "Triton", "GPU Profiling", "TensorRT"],
            description=(
                "Write custom CUDA kernels, fuse attention operators, and profile warp "
                "occupancy with Nsight Compute to accelerate LLM training and inference."
            ),
        ),
        JobPosting(
            job_id="JOB-007",
            title="Applied AI Engineer (RAG & Search)",
            company="TalentGraph Labs",
            location="Remote - US",
            remote=True,
            salary_min=155000,
            salary_max=195000,
            experience_years=3,
            skills=["RAG", "BM25", "Vector Search", "Cross-Encoder", "Python", "FastAPI"],
            description=(
                "Architect hybrid search pipelines combining dense embeddings, BM25 lexical "
                "matching, Reciprocal Rank Fusion (RRF), and cross-encoder rerankers for "
                "enterprise knowledge retrieval."
            ),
        ),
        JobPosting(
            job_id="JOB-008",
            title="Junior Data Analyst",
            company="RetailMetrics Co",
            location="Denver, CO",
            remote=False,
            salary_min=75000,
            salary_max=95000,
            experience_years=1,
            skills=["SQL", "Tableau", "Excel", "Python", "Pandas"],
            description=(
                "Create weekly merchandising dashboards, clean sales tables in SQL, "
                "and analyze seasonal revenue trends for regional store managers."
            ),
        ),
        JobPosting(
            job_id="JOB-009",
            title="MLOps & Kubernetes Platform Engineer",
            company="ScaleMesh",
            location="Seattle, WA",
            remote=True,
            salary_min=160000,
            salary_max=200000,
            experience_years=4,
            skills=["Kubernetes", "Terraform", "vLLM", "Prometheus", "Go", "Python"],
            description=(
                "Operate multi-tenant GPU clusters on Kubernetes, automate canary rollouts "
                "for model serving endpoints, and manage autoscaling with Prometheus metrics."
            ),
        ),
        JobPosting(
            job_id="JOB-010",
            title="NLP Research Engineer",
            company="LexiCore AI",
            location="New York, NY",
            remote=False,
            salary_min=175000,
            salary_max=225000,
            experience_years=4,
            skills=["Transformers", "PyTorch", "HuggingFace", "LoRA", "Evaluation"],
            description=(
                "Fine-tune bi-encoder embedding models and cross-encoder rerankers for "
                "domain-specific legal document retrieval and semantic matching."
            ),
        ),
        JobPosting(
            job_id="JOB-011",
            title="Analytics Engineer (dbt & Snowflake)",
            company="LedgerFlow",
            location="Austin, TX",
            remote=True,
            salary_min=130000,
            salary_max=160000,
            experience_years=3,
            skills=["dbt", "Snowflake", "SQL", "Airflow", "Data Modeling"],
            description=(
                "Own dimensional data models in Snowflake using dbt Core, enforce data "
                "quality tests in CI, and power executive financial reporting."
            ),
        ),
        JobPosting(
            job_id="JOB-012",
            title="Computer Vision Engineer",
            company="AutoSight Robotics",
            location="San Jose, CA",
            remote=False,
            salary_min=165000,
            salary_max=215000,
            experience_years=4,
            skills=["PyTorch", "OpenCV", "ONNX", "Object Detection", "Edge Inference"],
            description=(
                "Train real-time 3D object detection and tracking models for warehouse "
                "robotics and quantize networks via ONNX Runtime for embedded edge GPUs."
            ),
        ),
        JobPosting(
            job_id="JOB-013",
            title="Entry-Level ML Engineer",
            company="BrightPath EdTech",
            location="New York, NY",
            remote=True,
            salary_min=105000,
            salary_max=130000,
            experience_years=1,
            skills=["Python", "Scikit-learn", "XGBoost", "Pandas", "FastAPI"],
            description=(
                "Help build student dropout prediction models using Scikit-learn and "
                "XGBoost, and expose prediction endpoints via lightweight Python APIs."
            ),
        ),
        JobPosting(
            job_id="JOB-014",
            title="Staff Distributed Systems Engineer",
            company="StreamPulse",
            location="San Francisco, CA",
            remote=True,
            salary_min=210000,
            salary_max=265000,
            experience_years=7,
            skills=["Rust", "Kafka", "Distributed Consensus", "RocksDB", "gRPC"],
            description=(
                "Architect fault-tolerant event streaming storage engines using Raft "
                "consensus, zero-copy networking, and LSM-tree compaction."
            ),
        ),
        JobPosting(
            job_id="JOB-015",
            title="Senior Data Scientist - Forecasting",
            company="GridOptima Energy",
            location="Chicago, IL",
            remote=False,
            salary_min=145000,
            salary_max=180000,
            experience_years=4,
            skills=["Time Series", "LightGBM", "Prophet", "Python", "Feature Engineering"],
            description=(
                "Predict hourly regional electricity demand and renewable generation "
                "using quantile regression with LightGBM and hierarchical time-series models."
            ),
        ),
    ]
