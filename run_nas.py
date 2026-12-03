"""Local and Colab command line for the platform-aware audio NAS."""

import argparse
import json

from nas.config import DEFAULTS, ROOT, load_config, versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["resolve", "check", "fixture", "prepare", "package", "run", "analyze"],
    )
    parser.add_argument("--config", default=DEFAULTS)
    parser.add_argument("--runs", nargs="+", help="Run directories for offline analysis")
    parser.add_argument("--output", help="Analysis output directory")
    parser.add_argument("--dataset", help="Local UrbanSound8K root or audio folder")
    parser.add_argument(
        "--cache-dir",
        help="Cache store for prepare, completed cache folder for package",
    )
    parser.add_argument("--analysis-mode", choices=["single", "compare", "global"])
    parser.add_argument("--comparison", choices=["strict", "exploratory"], default="strict")
    parser.add_argument("--budget", type=int, help="Use the first N finalized slots of every run")
    parser.add_argument("--reference", type=float, help="Common analysis energy reference in mJ")
    parser.add_argument("--x-axis", default="finalized_slots")
    parser.add_argument("--energy-scale", choices=["linear", "log"], default="linear")
    parser.add_argument("--min-f1", type=float, default=0.)
    parser.add_argument("--max-energy", type=float, help="Selection budget in mJ")
    parser.add_argument("--stride-sweep", nargs="+", type=float, default=[], help="Post-hoc deadlines in seconds for recorded HIL latency")
    parser.add_argument("--e1", help="Paired random/trained CSV")
    parser.add_argument("--e4", help="Paired estimated/INA228 CSV")
    args = parser.parse_args()
    if args.command == "package":
        from nas.data import package_cache

        if not args.cache_dir or not args.output:
            parser.error("package requires --cache-dir and --output DIRECTORY")
        return package_cache(args.cache_dir, args.output)
    if args.command == "analyze":
        from nas.analysis import analyze

        if not args.runs or not args.output:
            parser.error("analyze requires --runs and --output")
        return analyze(args.runs, args.output, mode=args.analysis_mode, comparison=args.comparison,
                       budget=args.budget, reference=args.reference, x_axis=args.x_axis,
                       energy_scale=args.energy_scale, min_f1=args.min_f1, max_energy=args.max_energy,
                       e1=args.e1, e4=args.e4, stride_sweep=args.stride_sweep)
    overrides = {}
    if args.command == "prepare":
        if args.dataset:
            overrides.update(host="local", local_dataset_path=args.dataset)
        if args.cache_dir:
            overrides["feature_cache_dir"] = args.cache_dir
    cfg = load_config(args.config, overrides)
    if args.command == "resolve":
        from nas.protocol import energy_reference

        print(
            json.dumps(
                dict(settings=cfg, resolved_energy_reference_mj=energy_reference(cfg)),
                indent=2,
            )
        )
    elif args.command == "check":
        from nas.search import study

        study(cfg, "version_check", 0)
        print(versions())
    elif args.command == "fixture":
        from validation.fixture import create

        if cfg["environment"]["host"] != "local" or cfg["environment"]["measurement"] != "proxy":
            parser.error("fixture requires local proxy settings")
        create(ROOT / cfg["environment"]["local_dataset_path"])
    elif args.command == "prepare":
        from nas.data import datasets

        datasets(cfg)
    else:
        from nas.run import run

        run(cfg)


if __name__ == "__main__":
    main()
