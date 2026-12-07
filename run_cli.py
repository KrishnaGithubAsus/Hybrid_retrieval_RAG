"""Root entrypoint for the TalentGraph interactive 4-way comparison CLI."""

from pathlib import Path
import sys

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from talentgraph_rag.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
