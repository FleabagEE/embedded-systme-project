"""Local and Colab command line for the platform-aware audio NAS."""

import argparse

from nas.config import DEFAULTS, ROOT, load_config, versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "fixture", "prepare", "run", "analyze"])
    parser.add_argument("--config", default=DEFAULTS)
    parser.add_argument("--runs", nargs="+", help="Run directories for offline analysis")
    parser.add_argument("--output", help="Analysis output directory")
    args = parser.parse_args()
    if args.command == "analyze":
        from nas.analysis import analyze

        if not args.runs or not args.output:
            parser.error("analyze requires --runs and --output")
        return analyze(args.runs, args.output)
    cfg = load_config(args.config)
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
