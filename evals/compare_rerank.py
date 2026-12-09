"""From the repository root: python -m evals.compare_rerank [--validate-only]."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from openai import APIError

from app.rag.loader import load_documents
from app.rag.splitter import split_documents
from app.rag.reranker import RerankUnavailable, rerank


def label(doc):
    return (doc.metadata.get("question") or doc.page_content.splitlines()[0]).removeprefix("问：")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cases_file = Path(__file__).with_name("rerank_cases.jsonl")
    cases = [json.loads(line) for line in cases_file.read_text(encoding="utf-8").splitlines()]
    docs = load_documents("data/hiv_knowledge")
    chunks = split_documents(docs)
    labels = [label(doc) for doc in chunks]
    if len(set(labels)) != len(labels) or any(key not in labels for c in cases for key in c["gold"]):
        raise ValueError("Missing or ambiguous gold passage; review labels against corpus.")
    print(f"{len(cases)} cases, {len(chunks)} passages; gold labels validated.", flush=True)
    if args.validate_only:
        return
    from app.config import MODEL_NAME, EMBEDDING_MODEL
    from app.rag.retriever import build_retriever

    retriever = build_retriever()
    rows = []
    for case in cases:
        start = perf_counter()
        candidates = retriever.retrieve_candidates(case["query"], 10)
        recall_ms = round((perf_counter() - start) * 1000)
        start = perf_counter()
        try:
            selected = rerank(retriever.rank_model, case["query"], candidates, 3)
            error = None
        except RerankUnavailable as exc:
            selected = []
            error = type(exc.__cause__).__name__
        rows.append({**case, "top10": list(map(label, candidates)),
                     "baseline": list(map(label, candidates[:3])), "reranked": list(map(label, selected)),
                     "recall_ms": recall_ms, "extra_ms": round((perf_counter()-start)*1000), "error": error})
        print(f"{len(rows)}/{len(cases)}", flush=True)
        if len(rows) >= 3 and all(row["error"] for row in rows[-3:]):
            break
    answerable = [r for r in rows if r["gold"]]
    outside = [r for r in rows if not r["gold"]]
    def hits(key):
        return sum(bool(set(r["gold"]).intersection(r[key])) for r in answerable)
    def first_rank(row, key):
        return next((i for i, item in enumerate(row[key], 1) if item in row["gold"]), 0)
    for row in answerable:
        row["baseline_first_gold_rank"] = first_rank(row, "baseline")
        row["reranked_first_gold_rank"] = first_rank(row, "reranked")
    def mrr(key):
        return (round(sum(1 / rank for r in answerable if (rank := first_rank(r, key))) /
                      len(answerable), 4) if answerable else None)
    metrics = {"completed": len(rows), "answerable": len(answerable), "unanswerable": len(outside),
               "candidate_hits": hits("top10"), "baseline_hits_at_3": hits("baseline"),
               "reranked_hits_at_3": hits("reranked"),
               "baseline_mrr_at_3": mrr("baseline"), "reranked_mrr_at_3": mrr("reranked"),
               "baseline_false_selection": sum(bool(r["baseline"]) for r in outside),
               "reranked_false_selection": sum(bool(r["reranked"]) for r in outside),
               "successful_empty_outside": sum(not r["reranked"] and not r["error"] for r in outside),
               "errors": sum(bool(r["error"]) for r in rows),
               "extra_p95_ms": sorted(r["extra_ms"] for r in rows)[math.ceil(.95 * len(rows))-1]}
    report = {"timestamp": datetime.now(timezone.utc).isoformat(), "embedding": EMBEDDING_MODEL,
              "reranker": MODEL_NAME, "case_sha256": hashlib.sha256(cases_file.read_bytes()).hexdigest(),
              "corpus_sha256": hashlib.sha256(json.dumps(sorted((d.metadata["source"], d.page_content)
                                      for d in docs), ensure_ascii=False).encode()).hexdigest(),
              "metrics": metrics, "queries": rows}
    path = cases_file.with_name("rerank_results.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics), path)
    if len(rows) != len(cases) or metrics["errors"]:
        raise SystemExit("Model failures recorded; inspect before interpreting results.")


if __name__ == "__main__":
    try:
        main()
    except APIError as exc:
        raise SystemExit(f"Provider failure: {type(exc).__name__}, HTTP {getattr(exc, 'status_code', None)}")
