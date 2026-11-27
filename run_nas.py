"""Local and Colab command line for the platform-aware audio NAS."""

import argparse

from nas.config import DEFAULTS, ROOT, load_config, versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["check", "fixture", "prepare", "package", "run", "analyze"]
    )
    parser.add_argument("--config", default=DEFAULTS)
    parser.add_argument("--runs", nargs="+", help="Run directories for offline analysis")
    parser.add_argument("--output", help="Analysis output directory")
    parser.add_argument("--dataset", help="Local UrbanSound8K root or audio folder")
    parser.add_argument(
        "--cache-dir", help="Cache store for prepare, completed cache folder for package"
    )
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
        return analyze(args.runs, args.output)
    overrides = {}
    if args.command == "prepare":
        if args.dataset:
            overrides.update(host="local", local_dataset_path=args.dataset)
        if args.cache_dir:
            overrides["feature_cache_dir"] = args.cache_dir
    cfg = load_config(args.config, overrides)
    if args.command == "check":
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
