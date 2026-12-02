import argparse
import json
from pathlib import Path

from src.config import Settings
from src.paths import OutputPaths
from src.pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Правки Википедии: сбор, статистика слов, ML-датасет")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--wikis", nargs="+", default=["ruwiki", "enwiki"])
        command.add_argument("--articles", type=int, default=300,
                             help="сколько статей собрать; 0 — собирать без ограничения до Ctrl+C")
        command.add_argument("--revisions", type=int, default=100)
        command.add_argument("--delay", type=float, default=0.4)
        command.add_argument("--agent", default="WikiWordStats/1.0 (educational project; student@example.org)")
        command.add_argument("--root", default="wiki_stats_output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings(wikis=tuple(args.wikis), articles=args.articles,
                        revisions=args.revisions, delay=args.delay, user_agent=args.agent)
    pipeline = Pipeline(settings, OutputPaths(Path(args.root)).create())
    result = pipeline.collect() if args.command == "collect" else pipeline.analyze()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
