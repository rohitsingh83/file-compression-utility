"""The command line. Run `python -m potli --help`, or `potli --help` once installed."""
import argparse
import random
import re
import sys
from pathlib import Path

from . import Archive, CorruptData, TooSmall, deflate, pack_files, repair, squeeze, train

UNITS = {"": 1, "b": 1, "k": 1e3, "kb": 1e3, "m": 1e6, "mb": 1e6, "g": 1e9, "gb": 1e9}


def size(text: str) -> int:
    match = re.fullmatch(r"([0-9.]+)\s*([a-z]*)", text.strip().lower())
    if not match or match[2] not in UNITS:
        raise argparse.ArgumentTypeError(f"not a size: {text!r}. Write it like 25MB")
    return int(float(match[1]) * UNITS[match[2]])


def show(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def progress(stage: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        print(f"\r{stage} {done}/{total}   ", end="\n" if done == total else "", file=sys.stderr)


def command_pack(args) -> None:
    target = args.output or Path(args.paths[0]).resolve().name + ".potli"
    goal = args.link * 1e6 / 8 if args.link else args.goal
    report = pack_files(args.paths, target, goal, limit=args.fit, spare=args.spare, tick=progress)
    print(f"{target}: {show(report.raw)} -> {show(report.packed)} "
          f"({report.packed / max(1, report.raw):.1%}) in {report.seconds:.1f} s")
    if report.repeated:
        print(f"  {show(report.repeated)} appeared more than once and was stored once")
    if args.why:
        for k, b in enumerate(report.blocks, 1):
            print(f"  block {k}: {b.choice.facts.kind}, {show(b.raw)} -> {show(b.packed)} with {b.plan.label}")
            for t in sorted(b.choice.trials, key=lambda t: t.size):
                print(f"      {t.plan.label:<36} about {show(t.size):>9}  {t.seconds:8.2f} s")


def command_unpack(args) -> None:
    with Archive(args.archive) as a:
        count = a.extract(args.output, args.files or None)
    print(f"{count} files unpacked into {args.output}")


def command_list(args) -> None:
    with Archive(args.archive) as a:
        for f in a.files:
            print(f"{show(f['size']):>10}  {f['name']}")
        raw = sum(f["size"] for f in a.files)
        print(f"{len(a.files)} files, {show(raw)} in {show(a.size)}, {len(a.blocks)} blocks")


def command_test(args) -> int:
    with Archive(args.archive) as a:
        bad = a.test()
        if bad:
            hurt = [f["name"] for f in a.files if set(a.blocks_of(f["name"])) & set(bad)]
            print(f"DAMAGED: {len(bad)} of {len(a.blocks)} blocks. Files affected: {', '.join(hurt)}")
            print("Try: potli repair" if a.spare else "It has no spare pieces, so it cannot be repaired.")
            return 1
        for f in a.files:
            for _ in a.stream(f["name"]):
                pass
    print(f"OK: {len(a.files)} files match their checksums")
    return 0


def command_repair(args) -> int:
    damaged, fixed = repair(args.archive, args.output or args.archive)
    print(f"{damaged} damaged pieces, {fixed} repaired")
    return 0 if damaged == fixed else 1


def command_gzip(args) -> None:
    data = Path(args.file).read_bytes()
    target = Path(args.file + ".gz")
    target.write_bytes(deflate.gzip_compress(data))
    print(f"{target}: {show(len(data))} -> {show(target.stat().st_size)}. Any gzip tool can open it.")


def command_train(args) -> None:
    messages = [Path(p).read_bytes() for p in args.files]
    if len(messages) == 1:
        messages = messages[0].splitlines(keepends=True)
    random.Random(1).shuffle(messages)
    half = max(1, len(messages) // 2)
    known, new = messages[:half], messages[half:][:2000]
    dictionary = train(known, args.size)
    Path(args.output).write_bytes(dictionary)
    raw = sum(map(len, new))
    if raw:
        alone = sum(len(squeeze(m)) for m in new)
        shared = sum(len(squeeze(m, dictionary)) for m in new)
        print(f"{args.output}: {show(len(dictionary))} learned from {len(known)} messages")
        print(f"On {len(new)} other messages: {alone / raw:.1%} without it, {shared / raw:.1%} with it")


def build() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="potli", description="Packs files with the method that suits each part.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack", help="pack files and folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("-o", "--output")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--goal", choices=["quick", "balanced", "smallest"], default="balanced")
    choice.add_argument("--link", type=float, metavar="MBPS", help="least total time over a connection of this speed")
    choice.add_argument("--fit", type=size, metavar="SIZE", help="stay under a size, such as 25MB, as quickly as possible")
    p.add_argument("--spare", action="store_true", help="add about 6%% that can repair damage")
    p.add_argument("--why", action="store_true", help="show what was tried for every block")
    p.set_defaults(run=command_pack)
    p = sub.add_parser("unpack", help="unpack all files, or only the named ones")
    p.add_argument("archive")
    p.add_argument("files", nargs="*")
    p.add_argument("-o", "--output", default=".")
    p.set_defaults(run=command_unpack)
    for name, run, text in (("list", command_list, "list the files"), ("test", command_test, "look for damage")):
        p = sub.add_parser(name, help=text)
        p.add_argument("archive")
        p.set_defaults(run=run)
    p = sub.add_parser("repair", help="fix damage with the spare pieces")
    p.add_argument("archive")
    p.add_argument("-o", "--output")
    p.set_defaults(run=command_repair)
    p = sub.add_parser("gzip", help="write a standard .gz file")
    p.add_argument("file")
    p.set_defaults(run=command_gzip)
    p = sub.add_parser("train", help="make a dictionary for small messages")
    p.add_argument("files", nargs="+", help="one file per message, or one file with a message per line")
    p.add_argument("-o", "--output", default="messages.dict")
    p.add_argument("--size", type=size, default=16384)
    p.set_defaults(run=command_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build().parse_args(argv)
    try:
        return args.run(args) or 0
    except (CorruptData, TooSmall, OSError, ValueError, KeyError) as error:
        print(f"potli: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
