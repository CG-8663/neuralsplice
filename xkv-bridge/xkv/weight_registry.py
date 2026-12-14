"""Checked worker lifecycle protocol: python -m xkv.weight_registry join|leave PID MODEL STAGE."""
import argparse
import os
from pathlib import Path

from .wshare import ShareTable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("join", "leave"))
    parser.add_argument("pid", type=int)
    parser.add_argument("model")
    parser.add_argument("stage")
    args = parser.parse_args()
    root = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".local/state") / "splice"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    table = ShareTable(str(root / "weights.json"))
    holder = f"{args.stage}:{args.pid}"
    try:
        if args.action == "join":
            table.join_checked(args.pid, args.model, holder)
        else:
            table.leave(args.model, holder)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"weight registry: {holder}: {exc}\n")


if __name__ == "__main__":
    main()
