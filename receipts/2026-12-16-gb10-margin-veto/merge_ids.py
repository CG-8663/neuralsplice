#!/usr/bin/env python3
"""{name: ids} for the named prompts. usage: merge_ids.py OUT_DIR NAME..."""
import json
import sys

print(json.dumps({name: json.load(open(f"{sys.argv[1]}/ids-{name}.json")) for name in sys.argv[2:]}))
