import argparse
from pathlib import Path


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description="Build and share the Parth pretraining token shards.")
    commands = parser.add_subparsers(dest="command", required=True)
    build_args = commands.add_parser("build")
    build_args.add_argument("--output", type=Path, required=True)
    build_args.add_argument("--tokens", type=positive_int, required=True)
    build_args.add_argument("--sequence-length", type=positive_int, default=2048)
    build_args.add_argument("--shard-sequences", type=positive_int, default=16384)
    build_args.add_argument("--sample-mib", type=positive_int, default=32)
    build_args.add_argument("--batch-size", type=positive_int, default=128)
    build_args.add_argument("--seed", type=int, default=17)
    build_args.add_argument("--parts", type=positive_int, default=1)
    build_args.add_argument("--part", type=int, default=0)
    build_args.add_argument("--tokenizer", type=Path, help="Reuse a tokenizer from another run")
    build_args.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                            help="Reserve every source file used by an earlier run")
    build_args.add_argument("--exclude-packed-run", type=Path, action="append", default=[],
                            help="Also exclude exact tokenized documents from an earlier local run")
    publish_args = commands.add_parser("publish")
    publish_args.add_argument("--output", type=Path, required=True)
    verify_args = commands.add_parser("verify")
    for subparser in (publish_args, verify_args):
        subparser.add_argument("--repo", required=True)
        subparser.add_argument("--run", required=True)
    verify_args.add_argument("--revision")
    args = parser.parse_args()
    if args.command == "build":
        if not 0 <= args.part < args.parts:
            parser.error("--part must be between 0 and --parts - 1")
        from .build import build

        build(args)
    else:
        from .hub import publish, verify

        if args.command == "publish":
            publish(args.output, args.repo, args.run)
        else:
            verify(args.repo, args.run, args.revision)


if __name__ == "__main__":
    main()
