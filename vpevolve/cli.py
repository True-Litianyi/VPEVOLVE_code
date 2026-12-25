import argparse
import json


def main():
    parser = argparse.ArgumentParser(
        prog="vpevolve", description="Evolve OPC recipes with VPEvolve."
    )
    parser.add_argument("--config", default="configs/run.json")
    parser.add_argument(
        "--case", action="append", help="Dataset case ID; repeat to select several"
    )
    parser.add_argument("--layer", choices=("poly", "metal"))
    parser.add_argument("--output", default="data/runs/vpevolve")
    parser.add_argument(
        "--site",
        default="configs/site.json",
        help="Calibre, license and process-model settings",
    )
    parser.add_argument(
        "--model", help="Override the model profile for all three roles"
    )
    parser.add_argument("--workers", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate dependencies and freeze inputs without model or Calibre calls",
    )
    modes.add_argument(
        "--baseline-only",
        action="store_true",
        help="Measure the initial recipe with Calibre without calling the LLM",
    )
    args = parser.parse_args()
    from .runner import launch

    try:
        report = launch(
            args.config,
            args.output,
            case_ids=args.case,
            layer=args.layer,
            site_path=args.site,
            model_path=args.model,
            workers=args.workers,
            prepare_only=args.prepare_only,
            baseline_only=args.baseline_only,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
