"""Run a single local InternVL request or an interactive JSONL session."""

import argparse
import json
from pathlib import Path
import sys
from .runner import VisualRunner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="directory containing engine_strip.json")
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument(
        "--session",
        action="store_true",
        help="read one {kind,query,image?} object per input line",
    )
    p.add_argument(
        "--kind",
        choices=["agent", "ask"],
        default="ask",
    )
    p.add_argument("--question", default="")
    p.add_argument("--image", type=Path)
    args = p.parse_args()
    worker = VisualRunner(args.model, args.timeout)

    def run(kind, query, image=None):
        if kind == "agent":
            return worker.text(query)
        if kind != "ask":
            raise ValueError("仅支持 agent 或 ask")
        if image is None:
            raise ValueError("ask 需要本地图片或对比图板")
        return worker.ask(image, query)

    try:
        if args.session:
            for line in sys.stdin:
                try:
                    result = run(**json.loads(line))
                except Exception as exc:
                    result = {"error": str(exc)}
                print(json.dumps(result, ensure_ascii=False), flush=True)
        else:
            print(
                json.dumps(
                    run(args.kind, args.question, args.image),
                    ensure_ascii=False,
                )
            )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
