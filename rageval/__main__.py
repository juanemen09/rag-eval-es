"""CLI:  python -m rageval ask "pregunta" | eval | report | traces FILE.jsonl"""
import argparse
import json
import sys

from .pipeline import ROOT, RETRIEVERS, tuned_rag

EVAL_OUT = ROOT / "pipeline" / "02_eval" / "output"
REPORT_OUT = ROOT / "pipeline" / "03_report" / "output"


def main(argv=None):
    p = argparse.ArgumentParser(prog="rageval")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question with citations")
    a.add_argument("question")
    a.add_argument("--retriever", choices=RETRIEVERS, default="hybrid+rerank")
    a.add_argument("--chunking", choices=["heading", "fixed"], default="heading")
    a.add_argument("--generator", choices=["extractive", "llm"], default="extractive")
    a.add_argument("--trace", action="store_true", help="print the full trace as JSON")
    sub.add_parser("eval", help="fit on dev, score every config on test")
    sub.add_parser("report", help="write the markdown report from the last eval")
    t = sub.add_parser("traces", help="render a traces .jsonl file as one HTML page")
    t.add_argument("file")
    t.add_argument("-o", "--out", default=None)
    args = p.parse_args(argv)

    if args.cmd == "ask":
        rag = tuned_rag(args.chunking, retriever=args.retriever, generator=args.generator)
        res = rag.ask(args.question, trace_path=ROOT / "traces" / "ask.jsonl")
        if args.trace:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(res["answer"], "\n")
            for c in res["citations"]:
                print(f"[{c['n']}] {c['doc']} - {c['section']}")
            g = res["grounding"]
            print(f"\nconfidence {res['confidence']} | grounding {g.get('verdict')} | "
                  f"{res['timings_ms']['total']} ms | trace {res['id']}")
    elif args.cmd == "eval":
        from .evaluate import run
        from .report import write
        res = run(EVAL_OUT)
        print(write(EVAL_OUT / "results.json", REPORT_OUT / "report.md"))
        return 0 if res["end_to_end_test"]["answer_or_abstain_accuracy"] > 0 else 1
    elif args.cmd == "report":
        from .report import write
        print(write(EVAL_OUT / "results.json", REPORT_OUT / "report.md"))
    elif args.cmd == "traces":
        from .trace_html import write
        print(write(args.file, args.out))


if __name__ == "__main__":
    sys.exit(main())
