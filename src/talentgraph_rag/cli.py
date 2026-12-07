"""
rag_search_cli.py
-----------------
Interactive CLI for the TalentGraph Advanced Hybrid Retrieval Engine.

Compare all 4 retrieval strategies side-by-side on any query, inspect metadata
pre-filtering, toggle LLM Query Rewriting / Multi-Query / HyDE, and ask the
local Ollama LLM for a grounded job recommendation.

Commands:
  /filter remote=true max_exp=3 min_salary=145000 loc=New York
  /filter clear
  /rewrite on|off
  /multiquery on|off
  /hyde on|off
  /ask <query>       (runs full pipeline + Ollama grounded recommendation)
  /quit
"""

import shlex
from typing import Optional

from talentgraph_rag.engine.retrieval_engine import AdvancedRetrievalEngine, ComparisonReport
from talentgraph_rag.retrieval.metadata_filter import MetadataFilter


def parse_filter_command(args_str: str) -> Optional[MetadataFilter]:
    """Parses `/filter key=value ...` tokens into a MetadataFilter."""
    if not args_str.strip() or args_str.strip().lower() == "clear":
        return None

    flt = MetadataFilter()
    for token in shlex.split(args_str):
        if "=" not in token:
            continue
        key, val = token.split("=", 1)
        k = key.strip().lower()
        v = val.strip()
        if k in ("loc", "location"):
            flt.locations = [item.strip() for item in v.split(",") if item.strip()]
        elif k == "remote":
            flt.remote_only = v.lower() in ("true", "1", "yes")
        elif k == "min_salary":
            flt.min_salary = int(v)
        elif k == "max_exp":
            flt.max_experience = int(v)
        elif k == "min_exp":
            flt.min_experience = int(v)
        elif k == "skills":
            flt.required_skills = [item.strip() for item in v.split(",") if item.strip()]
    return flt


def print_report(report: ComparisonReport) -> None:
    print("\n" + "=" * 96)
    print(f"QUERY          : {report.query}")
    print(f"EFFECTIVE QUERY: {report.effective_query}")
    if len(report.multi_queries) > 1:
        print(f"MULTI-QUERIES  : {report.multi_queries}")
    print(f"METADATA FILTER: {report.filter_summary} (pool={report.matching_pool_size} jobs)")
    lat = report.latencies_ms
    print(
        f"LATENCY (ms)   : vec={lat.get('vector_ms', 0):.1f} | "
        f"bm25={lat.get('bm25_ms', 0):.1f} | "
        f"hybrid={lat.get('hybrid_ms', 0):.1f} | "
        f"rerank={lat.get('hybrid_rerank_ms', 0):.1f}"
    )
    print("-" * 96)

    if report.matching_pool_size == 0:
        print("  No jobs matched the active metadata filter.")
        return

    print(
        f"  {'VECTOR-ONLY':<21} | {'BM25-ONLY':<21} | "
        f"{'HYBRID (RRF)':<21} | {'HYBRID + RERANK'}"
    )
    print("  " + "-" * 20 + "+-" + "-" * 21 + "+-" + "-" * 21 + "+-" + "-" * 27)

    rows = max(
        len(report.vector_results),
        len(report.bm25_results),
        len(report.hybrid_results),
        len(report.rerank_results),
    )
    for i in range(rows):
        v_s = (
            f"#{report.vector_results[i].rank} {report.vector_results[i].job.job_id} "
            f"({report.vector_results[i].score:.2f})"
            if i < len(report.vector_results)
            else ""
        )
        b_s = (
            f"#{report.bm25_results[i].rank} {report.bm25_results[i].job.job_id} "
            f"({report.bm25_results[i].score:.2f})"
            if i < len(report.bm25_results)
            else ""
        )
        h_s = (
            f"#{report.hybrid_results[i].rank} {report.hybrid_results[i].job.job_id} "
            f"({report.hybrid_results[i].rrf_score:.4f})"
            if i < len(report.hybrid_results)
            else ""
        )
        r_s = (
            f"#{report.rerank_results[i].rank} {report.rerank_results[i].job.job_id} "
            f"(p={report.rerank_results[i].probability:.2f})"
            if i < len(report.rerank_results)
            else ""
        )
        print(f"  {v_s:<21} | {b_s:<21} | {h_s:<21} | {r_s}")

    if report.hyde_results:
        print("\n  HyDE Vector Top Hits:")
        for hr in report.hyde_results:
            print(f"    #{hr.rank} {hr.job.job_id} (sim={hr.score:.3f}) {hr.job.title}")

    print("\n  Final Reranked Details:")
    for r in report.rerank_results:
        print(
            f"    #{r.rank} {r.job.job_id} | {r.job.title:<36} | "
            f"{r.job.location} | {r.job.experience_years}y+ | ${r.job.salary_max:,} | "
            f"prob={r.probability:.3f}"
        )


def main() -> None:
    print("Initializing TalentGraph Advanced Retrieval Engine...")
    engine = AdvancedRetrievalEngine()
    ollama_ok = engine.llm.is_available()
    print(f"Indexed {len(engine.jobs)} jobs. Ollama ({engine.llm.model}) online: {ollama_ok}")
    print("Type a job query to compare all 4 strategies, or /help for commands.\n")

    active_filter: Optional[MetadataFilter] = None
    use_rewrite = False
    use_multi = False
    use_hyde = False

    while True:
        try:
            raw = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not raw:
            continue
        if raw.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye!")
            break
        if raw.lower() == "/help":
            print(
                "Commands:\n"
                "  /filter remote=true max_exp=3 min_salary=145000 loc=\"New York\"\n"
                "  /filter clear\n"
                "  /rewrite on|off       (LLM query expansion)\n"
                "  /multiquery on|off    (LLM multi-query + RRF)\n"
                "  /hyde on|off          (HyDE hypothetical job vector search)\n"
                "  /ask <query>          (compare + generate grounded Ollama recommendation)\n"
                "  /quit"
            )
            continue

        if raw.startswith("/filter"):
            arg = raw[len("/filter"):].strip()
            active_filter = parse_filter_command(arg)
            summary = active_filter.describe() if active_filter else "Cleared (all jobs)"
            print(f"Active filter: {summary}")
            continue

        if raw.startswith("/rewrite"):
            use_rewrite = raw.endswith("on")
            print(f"LLM Query Rewrite: {'ON' if use_rewrite else 'OFF'}")
            continue

        if raw.startswith("/multiquery"):
            use_multi = raw.endswith("on")
            print(f"Multi-Query Retrieval: {'ON' if use_multi else 'OFF'}")
            continue

        if raw.startswith("/hyde"):
            use_hyde = raw.endswith("on")
            print(f"HyDE Vector Search: {'ON' if use_hyde else 'OFF'}")
            continue

        ask_mode = False
        query = raw
        if raw.startswith("/ask "):
            ask_mode = True
            query = raw[len("/ask "):].strip()

        report = engine.compare(
            query=query,
            top_k=5,
            metadata_filter=active_filter,
            use_preprocess=True,
            use_query_rewrite=use_rewrite,
            use_multi_query=use_multi,
            use_hyde=use_hyde,
        )
        print_report(report)

        if ask_mode:
            answer, llm_ms = engine.answer_with_rag(query, report.rerank_results[:3])
            print("\n" + "-" * 96)
            print(f"GROUNDED LLM RECOMMENDATION ({engine.llm.model}, {llm_ms:.0f} ms):")
            print(answer)


if __name__ == "__main__":
    main()
