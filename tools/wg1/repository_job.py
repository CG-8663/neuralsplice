"""Print the DEV job for abba.py's `job` field. Argument: local llama.cpp checkout."""

import hashlib
import json
import subprocess
import sys

REV = "fb8774a79f7138415cb6d48d5fc85c632bfcdc0f"
QUESTIONS = """Which range of positions does seq_rm remove, and how are negative bounds interpreted?
How does seq_cp behave when source and destination sequences share a stream?
How does sequence copying differ when two streams do not match?
What properties must hold for contiguous KV slot allocation?
When can an occupied sliding-window cell be reused?
How does seq_keep change ownership of cells shared by other sequences?
Explain how a position shift is deferred and later applied.
How is a KV cache cleared, and what does the data argument control?
How does the implementation choose a stream for a sequence ID?
What does the allocator do when no valid slot exists for a proposed microbatch?
What does the KV cache record to restore state after a failed placement attempt?
How does the cache decide how many rows of attention history to expose?
Which layout differences affect copying the value cache?
Which compatibility checks protect the state load path?
How does a single-sequence state save differ from saving all sequences?
What happens to the search head when removing an earlier position?""".splitlines()


def repository_job(checkout):
    source = "<|im_start|>user\nReview the following llama.cpp source excerpt. Answer the question at the end using only this code.\n"
    for name in ("kv-cache", "memory-recurrent", "memory-hybrid", "context"):
        path = f"src/llama-{name}.cpp"
        source += (
            f"\n// File: {path}\n"
            + subprocess.check_output(["git", "-C", checkout, "show", f"{REV}:{path}"]).decode()
        )
    tasks = [
        {
            "id": f"q{i:02}",
            "root": "code",
            "suffix": f"\nQuestion: {q} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        }
        for i, q in enumerate(QUESTIONS)
    ]
    return {
        "roots": {"code": source},
        "root_n": 65536,
        "n_gen": 256,
        "waves": [tasks[i : i + 4] for i in range(0, 16, 4)],
    }


if __name__ == "__main__":
    job = json.dumps(repository_job(sys.argv[1]))
    if (
        hashlib.sha256(job.encode()).hexdigest()
        != "2e43d23f6ee6e3e06451e9810267f7ee9180bb4a1fc3f8e5cb59e27ec52e1e71"
    ):
        raise SystemExit("DEV job has changed")
    sys.stdout.write(job)
