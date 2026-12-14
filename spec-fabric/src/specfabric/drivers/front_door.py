"""Run the spec-fabric front door: one OpenAI-compatible HTTP port for the
whole composed fabric (speculative SF1 + composer-routed single/xkv).

Usage:
  PYTHONPATH=src python3 -m specfabric.drivers.front_door \
    --config front-door.json --bind 0.0.0.0 --port 8000

front-door.json:
  {"router": "http://h:p",                       // hc-composer route service
   "spec": {"draft_url": "http://d:8144",        // llama.cpp draft engine
            "verify_url": "http://v:8145",       // llama.cpp target engine
            "draft_proxy": "h:port"},            // optional SF1 draft proxy
   "mode": "greedy", "depth": 4, "seed": 1234, "cover": 0.9}
"""

from __future__ import annotations

import argparse
import sys
from http.server import ThreadingHTTPServer

from ..front_door import FrontDoor, load_config, make_server


def run(args: argparse.Namespace) -> int:
    door = FrontDoor(load_config(args.config))
    server = make_server(door, args.bind, args.port)
    print(f"front door: http://{args.bind}:{args.port} (OpenAI /v1/*)", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="front-door config JSON")
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    sys.exit(run(p.parse_args()))
