"""Measure how well the system works, using the hand-checked questions in golden_set.jsonl.

    python -m eval.run_eval            # search quality only (fast)
    python -m eval.run_eval --answers  # also generate full answers and check them
    python -m eval.run_eval --gate     # fail (exit 1) if quality is below eval/baseline.json

Search quality is measured three ways, to show what each part adds:
  vector         search by meaning only
  hybrid         meaning + keywords, merged with Reciprocal Rank Fusion
  hybrid+rerank  the above, then reordered by the reranker (what the app uses)

Metrics:
  hit rate@5  share of questions where a correct section is in the top 5
  MRR         mean reciprocal rank: 1 if the correct section is 1st, 0.5 if 2nd, 0.33 if 3rd...
"""

import argparse
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

from bns_rag import config
from bns_rag.answer.generate import answer
from bns_rag.search.retrieve import search

HERE = Path(__file__).parent
MODES = ["vector", "hybrid", "hybrid+rerank"]


def load_golden() -> list[dict]:
    return [json.loads(line) for line in open(HERE / "golden_set.jsonl")]


def ranked_refs(hits) -> list[str]:
    return list(dict.fromkeys(h.ref for h in hits))  # one entry per section


def evaluate_search(golden: list[dict]) -> tuple[dict, list[dict]]:
    in_scope = [g for g in golden if g["expected"]]
    table, rows = {}, []
    for mode in MODES:
        hits_at_5, rr = 0, 0.0
        for g in golden:
            results = search(g["question"], mode=mode, top_k=config.TOP_K)
            refs = ranked_refs(results)[:config.TOP_K]
            if mode == "hybrid+rerank":
                best = max((h.score for h in results if h.score is not None), default=None)
                direct = any("direct" in h.found_by for h in results)
                rows.append({**g, "top5": refs, "best_score": best, "direct": direct})
            if not g["expected"]:
                continue
            rank = next((i for i, r in enumerate(refs, 1) if r in g["expected"]), None)
            if rank:
                hits_at_5 += 1
                rr += 1 / rank
        table[mode] = {"hit_rate@5": hits_at_5 / len(in_scope), "mrr": rr / len(in_scope)}
        print(f"  {mode:14s} hit rate@5 = {table[mode]['hit_rate@5']:.1%}   "
              f"MRR = {table[mode]['mrr']:.3f}")
    return table, rows


def best_threshold(rows: list[dict]) -> tuple[float, float]:
    """Pick the reranker score below which we say "not found".

    We try the midpoint between every pair of neighbouring scores, and keep the one that
    sorts the most questions correctly (in-scope above, out-of-scope below). On a tie we
    prefer the widest gap, so the threshold is not balanced on the edge of one question.
    """
    scored = [r for r in rows if r["best_score"] is not None and not r["direct"]]
    values = sorted({r["best_score"] for r in scored})
    best = (config.REFUSE_BELOW, -1.0, -1.0)  # threshold, accuracy, gap
    for lo, hi in pairwise(values):
        t = (lo + hi) / 2
        acc = sum((r["best_score"] >= t) == bool(r["expected"]) for r in scored) / len(scored)
        if (acc, hi - lo) > (best[1], best[2]):
            best = (t, acc, hi - lo)
    return round(best[0], 2), best[1]


def evaluate_answers(golden: list[dict]) -> dict:
    stats = {"answered_correctly": 0, "in_scope": 0, "refused_correctly": 0, "out_of_scope": 0,
             "wrong_citations": 0}
    for g in golden:
        a = answer(g["question"])
        if g["expected"]:
            stats["in_scope"] += 1
            if a.found and set(a.cited) & set(g["expected"]):
                stats["answered_correctly"] += 1
        else:
            stats["out_of_scope"] += 1
            stats["refused_correctly"] += not a.found
        stats["wrong_citations"] += len(a.bad_citations)
        mark = "ok " if (a.found and set(a.cited) & set(g["expected"])) or \
                        (not g["expected"] and not a.found) else "XX "
        print(f"  {mark}{g['question'][:60]:60s} cited={a.cited}")
    return stats


def check_baseline(table: dict) -> bool:
    """The CI gate: is search quality at least as good as the saved baseline?

    To raise the bar after an improvement, edit eval/baseline.json in the same commit.
    """
    baseline = json.loads((HERE / "baseline.json").read_text())
    mode, minimum = baseline["mode"], baseline["min_hit_rate@5"]
    got = table[mode]["hit_rate@5"]
    ok = got >= minimum
    print(f"\nGate: {mode} hit rate@5 = {got:.1%}, baseline {minimum:.1%} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also check full answers")
    parser.add_argument("--gate", action="store_true",
                        help="exit with an error if search quality is below eval/baseline.json")
    args = parser.parse_args()

    golden = load_golden()
    print(f"{len(golden)} questions ({sum(1 for g in golden if g['expected'])} in scope)\n")
    started = time.time()
    print("Search quality:")
    table, rows = evaluate_search(golden)

    t, acc = best_threshold(rows)
    print(f"\nRefusal threshold: best value {t:.2f} separates in/out of scope with "
          f"{acc:.0%} accuracy (currently set to {config.REFUSE_BELOW}).")

    misses = [r for r in rows if r["expected"] and not set(r["top5"]) & set(r["expected"])]
    if misses:
        print("\nMissed (hybrid+rerank):")
        for r in misses:
            print(f"  {r['question'][:70]:70s} expected {r['expected']} got {r['top5'][:3]}")

    report = {"search": table, "threshold": {"best": t, "accuracy": acc}, "rows": rows}
    if args.answers:
        print("\nFull answers:")
        report["answers"] = evaluate_answers(golden)
        s = report["answers"]
        print(f"\n  answered with a correct citation: {s['answered_correctly']}/{s['in_scope']}"
              f"\n  refused out-of-scope questions:   {s['refused_correctly']}/{s['out_of_scope']}"
              f"\n  citations to sections not found:  {s['wrong_citations']}")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved eval/results/latest.json ({time.time() - started:.0f}s)")
    if args.gate and not check_baseline(table):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
