"""Root entrypoint for running the 7-query IR evaluation benchmark."""

from pathlib import Path
import sys

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from talentgraph_rag.engine.evaluate_retrieval import run_benchmark  # noqa: E402


if __name__ == "__main__":
    run_benchmark(top_k=5, include_llm_rewrite=True)
