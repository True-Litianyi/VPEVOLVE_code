"""Small explicit CLI; planning never launches model or physical jobs."""

import argparse
import json

from .paths import resolve


def main():
    parser = argparse.ArgumentParser(prog="vpevolve")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--case", required=True)
    prepare.add_argument("--site", required=True)
    prepare.add_argument("--output", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--config", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    backend = sub.add_parser("physical-backend")
    backend.add_argument("--request", required=True)
    backend.add_argument("--response", required=True)
    matrix = sub.add_parser("matrix")
    matrix.add_argument("--config", required=True)
    matrix.add_argument("--output", required=True)
    matrix.add_argument("--execute", action="store_true")
    matrix.add_argument("--workers", type=int, default=1)
    summary = sub.add_parser("summarize")
    summary.add_argument("--matrix", required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        from .orchestrator.summary import summarize

        print(json.dumps(summarize(resolve(args.matrix)), ensure_ascii=False, indent=2))
    elif args.command == "matrix":
        from .orchestrator.matrix import execute_matrix

        print(
            json.dumps(
                execute_matrix(
                    args.config, args.output, execute=args.execute, workers=args.workers
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "prepare":
        from .environment.prepare import prepare

        print(
            prepare(
                args.case,
                json.loads(resolve(args.site).read_text()),
                resolve(args.output),
            )
        )
    elif args.command == "plan":
        from .orchestrator.run import freeze

        print(
            json.dumps(
                freeze(json.loads(resolve(args.config).read_text())),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "run":
        from .orchestrator.run import run

        print(json.dumps(run(args.config, args.output), ensure_ascii=False, indent=2))
    else:
        from .environment.physical import backend

        backend(resolve(args.request), resolve(args.response))
