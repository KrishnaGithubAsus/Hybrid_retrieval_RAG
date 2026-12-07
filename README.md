<div align="center">

# 🔍 Hybrid Retrieval & Reranking RAG Engine

**A modular, 100% local two-stage Hybrid RAG retrieval engine combining Dense Vector Search, from-scratch Okapi BM25, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, Metadata Pre-Filtering, and Ollama Query Intelligence (Query Rewriting, Multi-Query & HyDE).**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Zero%20PyTorch-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Embeddings](https://img.shields.io/badge/Bi--Encoder-all--MiniLM--L6--v2-FFD21E?style=for-the-badge)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Reranker](https://img.shields.io/badge/Cross--Encoder-ms--marco--MiniLM--L--6--v2-FF6B35?style=for-the-badge)](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2%3A1b-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)

</div>

---

## 🎯 Overview

Standard RAG pipelines rely solely on dense vector cosine similarity—which struggles when users query broad concepts (`"gradient boosting"`) while documents list concrete frameworks (`"XGBoost Developer"`, `"LightGBM Engineer"`), or when rare technical acronyms (`"dbt"`, `"CUDA"`, `"SHAP"`) decide relevance.

This project implements a transparent, **two-stage Hybrid Retrieval Engine** that benchmarks **four retrieval strategies side-by-side**:
1. **Vector-Only Retrieval** — Dense semantic embeddings via Bi-Encoder
2. **BM25-Only Retrieval** — From-scratch Okapi BM25 lexical matching
3. **Hybrid Retrieval** — Dense + Lexical lists fused with Reciprocal Rank Fusion (RRF)
4. **Hybrid + Cross-Encoder Reranking** — Joint Stage-2 precision scoring with Metadata Pre-Filtering & optional LLM Query Intelligence

> **Zero-PyTorch Runtime:** Both the `all-MiniLM-L6-v2` Bi-Encoder and the `ms-marco-MiniLM-L-6-v2` Cross-Encoder execute natively on CPU using **`onnxruntime` + HuggingFace `tokenizers` + `numpy`**, keeping the footprint lightweight and avoiding heavy PyTorch runtime dependencies.

---

## ✨ Core Components

| Component | Implementation Details | Module |
| :--- | :--- | :--- |
| **Dense Vector Search** | 384-d L2-normalized embeddings (`all-MiniLM-L6-v2` ONNX) + dot-product cosine similarity | [`vector_retriever.py`](src/talentgraph_rag/retrieval/vector_retriever.py) |
| **Okapi BM25** | Implemented from scratch (`k1=1.5`, `b=0.75`), technical-token regex (`c++`, `scikit-learn`), TF/IDF `explain()` | [`bm25_retriever.py`](src/talentgraph_rag/retrieval/bm25_retriever.py) |
| **Hybrid Fusion (RRF)** | `1 / (60 + rank)` rank fusion with a `BM25 > 0` guard so zero-overlap docs get no free points | [`hybrid_retriever.py`](src/talentgraph_rag/retrieval/hybrid_retriever.py) |
| **Cross-Encoder Reranker** | Joint `[CLS] query [SEP] doc [SEP]` attention scoring (`ms-marco-MiniLM-L-6-v2` ONNX) as Stage 2 | [`reranker.py`](src/talentgraph_rag/retrieval/reranker.py) |
| **Metadata Pre-Filtering** | Pre-filters (`location`, `remote`, `min_salary`, `exp`, `skills`) while keeping global BM25 IDF calibrated | [`metadata_filter.py`](src/talentgraph_rag/retrieval/metadata_filter.py) |
| **Query Rewriting** | Conversational prefix cleanup + 2-shot Ollama (`llama3.2:1b`) term expansion anchored to original query | [`query_processor.py`](src/talentgraph_rag/query/query_processor.py) |
| **Multi-Query Retrieval** | Generates diverse query perspectives, runs Hybrid RRF per variant, and merges via Multi-RRF | [`query_processor.py`](src/talentgraph_rag/query/query_processor.py) |
| **HyDE** | Generates a hypothetical job snippet via Ollama and embeds it for symmetric doc-to-doc vector search | [`query_processor.py`](src/talentgraph_rag/query/query_processor.py) |
| **Engine, Benchmark & CLI** | 4-way comparator, grounded Ollama Q&A, and `Precision@K` / `Recall@K` / `MRR` / `nDCG@K` evaluation | [`retrieval_engine.py`](src/talentgraph_rag/engine/retrieval_engine.py), [`evaluate_retrieval.py`](src/talentgraph_rag/engine/evaluate_retrieval.py) |

---

## 🏗️ Architecture & Pipeline Flow

### 1. End-to-End Two-Stage Retrieval Pipeline

```mermaid
flowchart LR
    User(["User Query + MetadataFilter"])
    Pre["Query Intelligence<br/>Preprocess / Rewrite / Multi-Query / HyDE"]
    Filter["Metadata Pre-Filter<br/>location, remote, salary, exp, skills"]
    Vec["Vector Retriever<br/>all-MiniLM-L6-v2 ONNX"]
    BM25["BM25 Retriever<br/>Okapi BM25 k1=1.5, b=0.75"]
    RRF["Reciprocal Rank Fusion<br/>1 / 60 + rank"]
    Rerank["Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2 ONNX"]
    LLM["Local Ollama llama3.2:1b<br/>Grounded Recommendation"]

    User --> Pre
    User --> Filter
    Pre --> Vec
    Pre --> BM25
    Filter -. "allowed_job_ids" .-> Vec
    Filter -. "allowed_job_ids" .-> BM25
    Vec --> RRF
    BM25 --> RRF
    RRF -- "Top-12 Stage-1 Candidates (~2-14 ms)" --> Rerank
    Rerank -- "Top-K Reranked Results (~400 ms)" --> LLM
```

### 2. Why Two Stages? (Bi-Encoder vs. Cross-Encoder)

```mermaid
sequenceDiagram
    actor User
    participant QI as QueryIntelligence (Ollama)
    participant S1 as Stage 1: Hybrid RRF (Vector + BM25)
    participant S2 as Stage 2: Cross-Encoder (ONNX)
    participant LLM as Ollama (/api/chat)

    User->>QI: "Find jobs requiring experience with gradient boosting."
    QI-->>S1: "gradient boosting scikit-learn XGBoost LightGBM PyTorch"
    S1->>S1: Pre-filter valid IDs -> Vector + BM25 -> RRF (k=60)
    S1-->>S2: Top-12 candidates (~2-14 ms)
    S2->>S2: Cross-attention over [CLS] query [SEP] job [SEP] (~400 ms)
    S2-->>LLM: Top-K grounded job postings + relevance probabilities
    LLM-->>User: Grounded answer citing [JOB-003], [JOB-005], [JOB-001]
```

---

## 📁 Project Structure

```text
Hybrid_Retrieval_RAG/
├── src/
│   └── talentgraph_rag/
│       ├── __init__.py
│       ├── cli.py                          # Interactive REPL to compare all 4 strategies & test filters
│       ├── data/
│       │   ├── __init__.py
│       │   └── jobs_dataset.py             # 15 curated ML, Data, and Backend job postings + metadata
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── vector_retriever.py         # ONNX all-MiniLM-L6-v2 dense vector retriever
│       │   ├── bm25_retriever.py           # Okapi BM25 from scratch + TF/IDF score breakdown
│       │   ├── hybrid_retriever.py         # Reciprocal Rank Fusion (RRF) with zero-score guard
│       │   ├── reranker.py                 # ONNX ms-marco-MiniLM-L-6-v2 Cross-Encoder reranker
│       │   └── metadata_filter.py          # Structured metadata pre-filtering
│       ├── query/
│       │   ├── __init__.py
│       │   ├── ollama_client.py            # Lightweight HTTP client for local Ollama (/api/chat)
│       │   └── query_processor.py          # Preprocessing, 2-shot rewriting, Multi-Query, HyDE
│       └── engine/
│           ├── __init__.py
│           ├── retrieval_engine.py         # Unified 4-way comparison engine + grounded RAG Q&A
│           └── evaluate_retrieval.py       # Quantitative IR benchmark (P@K, R@K, MRR, nDCG@K)
├── demos/
│   ├── _bootstrap.py                       # Ensures src/ is on sys.path for standalone demo scripts
│   ├── step1_baseline_demo.py              # Vector-only baseline & semantic dilution cases
│   ├── step2_bm25_demo.py                  # IDF rarity, TF saturation & BM25 vs Vector
│   ├── step3_hybrid_demo.py                # Naive score summation failure vs Reciprocal Rank Fusion
│   ├── step4_rerank_demo.py                # Cross-Encoder reranking & Stage-1 vs Stage-2 latency
│   ├── step5_filter_demo.py                # Post-filtering collapse vs pre-filtering
│   └── step6_query_intelligence_demo.py    # Query Rewriting, Multi-Query RRF & HyDE (Ollama)
├── tests/
│   └── test_retrieval_engine.py            # Fast offline pytest suite (8 unit & integration tests)
├── run_cli.py                              # Root launcher for interactive search CLI
├── run_benchmark.py                        # Root launcher for the 7-query IR evaluation benchmark
├── pyproject.toml                          # Package metadata & pytest configuration
├── requirements.txt                        # Runtime & test dependencies (zero PyTorch)
├── .gitignore                              # Excludes caches, bytecode, and virtual environments
└── README.md                               # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites
1. **[Python 3.10+](https://www.python.org/downloads/)**
2. **[Ollama](https://ollama.com/download)** *(optional — required only for Query Rewriting, Multi-Query, HyDE, and `/ask` grounded answers; all core Vector, BM25, Hybrid RRF, Reranking, Filtering, and offline tests run without Ollama)*:
   ```bash
   ollama pull llama3.2:1b
   ```

### Installation
```bash
git clone https://github.com/KrishnaGithubAsus/Hybrid_retrieval_RAG.git
cd Hybrid_retrieval_RAG
pip install -r requirements.txt
```
*(On first run, `huggingface-hub` downloads and caches the `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` ONNX weights locally.)*

---

## 💻 Usage

### 1. Launch the Interactive 4-Way Comparison CLI
```bash
python run_cli.py
```

**CLI Commands:**
| Command | Action |
| :--- | :--- |
| `<query>` | Compare Vector-Only, BM25-Only, Hybrid RRF, and Hybrid + Rerank side-by-side |
| `/filter remote=true max_exp=3 min_salary=145000 loc="New York"` | Apply structured metadata pre-filters |
| `/filter clear` | Reset active metadata filters |
| `/rewrite on\|off` | Toggle Ollama query expansion before retrieval |
| `/multiquery on\|off` | Toggle Multi-Query RRF retrieval |
| `/hyde on\|off` | Toggle HyDE hypothetical-document vector search |
| `/ask <query>` | Run 4-way retrieval + generate a grounded Ollama recommendation |
| `/quit` | Exit the CLI |

**Example CLI Output:**
```text
search> /filter remote=true max_exp=3 min_salary=145000
Active filter: remote=True AND salary_max >= $145,000 AND exp <= 3y
search> Find jobs requiring experience with gradient boosting.

================================================================================================
QUERY          : Find jobs requiring experience with gradient boosting.
EFFECTIVE QUERY: gradient boosting
METADATA FILTER: remote=True AND salary_max >= $145,000 AND exp <= 3y (pool=5 jobs)
LATENCY (ms)   : vec=3.3 | bm25=0.1 | hybrid=2.5 | rerank=151.1
------------------------------------------------------------------------------------------------
  VECTOR-ONLY           | BM25-ONLY             | HYBRID (RRF)          | HYBRID + RERANK
  --------------------+----------------------+----------------------+----------------------------
  #1 JOB-003 (0.35)     | #1 JOB-003 (5.23)     | #1 JOB-003 (0.0328)   | #1 JOB-003 (p=0.98)
  #2 JOB-001 (0.12)     | #2 JOB-001 (0.00)     | #2 JOB-001 (0.0161)   | #2 JOB-011 (p=0.00)
  #3 JOB-007 (0.05)     | #3 JOB-004 (0.00)     | #3 JOB-007 (0.0159)   | #3 JOB-007 (p=0.00)
  #4 JOB-004 (-0.00)    | #4 JOB-007 (0.00)     | #4 JOB-004 (0.0156)   | #4 JOB-001 (p=0.00)
  #5 JOB-011 (-0.01)    | #5 JOB-011 (0.00)     | #5 JOB-011 (0.0154)   | #5 JOB-004 (p=0.00)
```

### 2. Run the Quantitative IR Benchmark
Evaluate all four core retrieval modes alongside LLM Query Rewriting across 7 labeled queries (conceptual, exact-keyword, filtered, and synonym traps):
```bash
python run_benchmark.py
```

**Observed Benchmark Results (`K = 5`):**

| Strategy | Precision@5 | Recall@5 | MRR | nDCG@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vector-Only** | `0.286` | `0.964` | `1.000` | `0.976` | `6.8 ms` |
| **BM25-Only** *(score > 0)* | `0.695` | `0.857` | `0.929` | `0.840` | `0.1 ms` |
| **Hybrid (RRF)** | `0.286` | `0.964` | `1.000` | `0.976` | `13.9 ms` |
| **Hybrid + Cross-Encoder** | `0.286` | `0.964` | `0.905` | `0.881` | `400.2 ms` |
| **Query Rewrite + Hybrid + Rerank** | `0.314` | **`1.000`** | `0.929` | `0.945` | `2824.3 ms` |

### 3. Run Individual Component Demos
Explore each retrieval stage in isolation:
```bash
python demos/step1_baseline_demo.py            # Dense Vector baseline & semantic dilution
python demos/step2_bm25_demo.py                # BM25 IDF, TF saturation & lexical blind spots
python demos/step3_hybrid_demo.py              # Naive sum failure vs Reciprocal Rank Fusion
python demos/step4_rerank_demo.py              # Cross-Encoder reranking & Stage-1 vs Stage-2 latency
python demos/step5_filter_demo.py              # Post-filtering collapse vs pre-filtering
python demos/step6_query_intelligence_demo.py  # Query Rewriting, Multi-Query RRF & HyDE (Ollama)
```

---

## 🧪 Running Tests

Run the offline `pytest` suite (8 unit and integration tests using deterministic fake models for BM25 math, RRF fusion, metadata pre-filtering, query rewrite anchoring, IR metrics, and `AdvancedRetrievalEngine.compare()`):
```bash
python -m pytest -v
```

---

## 💡 Design Rationale & Retrieval Insights

1. **Rank fusion beats raw score addition:** Cosine similarity is bounded in `[-1, 1]` while BM25 scores are unbounded (`0` to `10+`), so naive addition lets BM25 dominate semantic matches. Reciprocal Rank Fusion (`1 / (60 + rank)`) combines rankings cleanly regardless of score scale.
2. **Exclude zero-score BM25 documents from RRF:** Guarding `BM25 > 0` prevents non-matching documents from earning arbitrary positional RRF credit based solely on list ordering.
3. **Why two-stage retrieval scales:** Stage-1 Hybrid RRF executes in **`~2–14 ms`**, narrowing the corpus to top candidates (`candidate_k=12`) before Stage-2 Cross-Encoder attention scoring runs in **`~400 ms`**—balancing speed with fine-grained query-document interaction.
4. **Pre-filtering preserves recall and IDF calibration:** Filtering *after* top-5 retrieval causes top-K collapse under strict constraints (missing valid hits like `JOB-001` XGBoost Developer), whereas pre-filtering restricts candidate pools upfront while preserving global BM25 IDF statistics and reducing Stage-2 latency.
5. **Query rewriting & HyDE bridge vocabulary gaps:** General-purpose rerankers (MS MARCO) can under-score domain synonyms (`gradient boosting` ↔ `XGBoost`). Anchoring original user terms with 2-shot LLM expansion lifted benchmark `Recall@5` to **`1.000`**, and HyDE increased `JOB-006` (`CUDA`) cosine similarity on `"low-latency inference on graphics cards"` from `0.218` to **`0.550`**.

---

## 🛠️ Tech Stack

- **Embeddings (Bi-Encoder):** `sentence-transformers/all-MiniLM-L6-v2` via `onnxruntime` + `tokenizers` + `numpy`
- **Lexical Retrieval:** From-scratch Okapi BM25 (`collections.Counter`, `math`, `re`)
- **Reranking (Cross-Encoder):** `cross-encoder/ms-marco-MiniLM-L-6-v2` via `onnxruntime`
- **Local LLM:** [Ollama](https://ollama.com/) (`llama3.2:1b` via `requests` over `http://localhost:11434/api/chat`)
- **Testing:** `pytest` (offline deterministic mocks + unit tests)
