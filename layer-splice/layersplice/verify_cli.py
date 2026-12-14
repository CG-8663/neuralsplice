"""Legacy module invocation; composer owns the `splice` console script."""
import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _load(name):
    path = TOOLS / name
    if not path.is_file():
        print(f"splice: {path} not found - run from a repo checkout",
              file=sys.stderr)
        raise SystemExit(2)
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    if spec is None or spec.loader is None:
        print(f"splice: cannot load {path}", file=sys.stderr)
        raise SystemExit(2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: splice <tool> [args...]\n"
              "tools: verify-pr")
        return 2
    tool, rest = argv[0], argv[1:]
    if tool == "verify-pr":
        return _load("splice_verify_pr.py").main(rest)
    print(f"splice: unknown tool {tool!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
