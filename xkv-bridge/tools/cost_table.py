"""Print XKV stream sizes and wire-ceiling transfer times (markdown).

usage: PYTHONPATH=xkv-bridge python xkv-bridge/tools/cost_table.py
"""

from xkv import costmodel, wire

MODELS = {  # name: (layers, kv heads, head dim), from the checkpoints' config.json
    "Llama-3.1-8B": (32, 8, 128),
    "Qwen3-32B": (64, 8, 128),
    "Llama-3.3-70B": (80, 8, 128),
}
FORMATS = {"bf16": wire.TensorFormat("bf16"), "f8e4m3": wire.TensorFormat("f8e4m3"), "q8_0": wire.TensorFormat("q8_0")}
TOKENS = (4096, 16384, 65536)
CHUNK = 1024


def main() -> None:
    links = list(costmodel.LINKS.values())
    print("| Model | Tokens | Encoding | Stream MiB | " + " | ".join(link.name for link in links) + " |")
    print("|---|---|---|---|" + "---|" * len(links))
    for name, (layers, h, d) in MODELS.items():
        for n in TOKENS:
            for enc, fmt in FORMATS.items():
                desc = wire.Descriptor(name, layers, h, d, d, "split_half", 5e5, n, 0, fmt, fmt)
                b = costmodel.stream_bytes(desc, CHUNK)
                times = " | ".join(f"{link.transfer_s(b):.3f} s" for link in links)
                print(f"| {name} | {n} | {enc} | {b / 2**20:.1f} | {times} |")


if __name__ == "__main__":
    main()
