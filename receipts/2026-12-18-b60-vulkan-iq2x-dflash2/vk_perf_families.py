import re
import sys

src, dst = sys.argv[1], sys.argv[2]
out = []
on = False
with open(src) as fh:
    for line in fh:
        if line.startswith("Vulkan Timings"):
            if on:
                break
            on = True
            out.append(line)
            continue
        if on:
            if re.match(r".+?: \d+ x [\d.]+ us = [\d.]+ us", line):
                out.append(line)
            else:
                break
with open(dst, "w") as fh:
    fh.writelines(out)
rows = []
for line in out[1:]:
    m = re.match(r"(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us", line)
    rows.append((m.group(1), int(m.group(2)), float(m.group(4))))
tot = sum(r[2] for r in rows)
n = sum(r[1] for r in rows)
print(f"groups={len(rows)} calls={n} total_ms={tot / 1000:.1f} mean_us={tot / n:.1f}")
FAMS = [
    ("RMS_NORM*", lambda k: k.startswith("RMS_NORM")),
    ("f32 router m=256", lambda k: k.startswith("MUL_MAT_VEC f32 m=256")),
    ("MoE vec (ID_VEC + ID_MUL_VEC)", lambda k: k.startswith(("MUL_MAT_ID_VEC", "MUL_MAT_ID_MUL MUL_MAT_ID_VEC"))),
    ("MUL_MAT_ID nonvec", lambda k: k.startswith("MUL_MAT_ID iq")),
    ("SCALE", lambda k: k.startswith("SCALE")),
    ("small elementwise", lambda k: k.split()[0].rstrip(":") in {
        "SIGMOID", "ADD", "MUL", "GLU", "CONCAT", "CPY", "CONT", "FILL", "ABS", "CLAMP", "SIGMOID_MUL",
        "MULTI_ADD"}),
    ("MUL_MAT_VEC quantized+f16", lambda k: k.startswith("MUL_MAT_VEC") and not k.startswith("MUL_MAT_VEC f32")),
    ("MUL_MAT_VEC f32 (all)", lambda k: k.startswith("MUL_MAT_VEC f32")),
    ("FLASH_ATTN_EXT", lambda k: k.startswith("FLASH")),
    ("DSV4_HC", lambda k: k.startswith("DSV4")),
    ("GATED_DELTA_NET", lambda k: k.startswith("GATED")),
    ("LIGHTNING_INDEXER", lambda k: k.startswith("LIGHTNING")),
]
for lab, p in FAMS:
    s = [r for r in rows if p(r[0])]
    c = sum(r[1] for r in s)
    t = sum(r[2] for r in s)
    print(f"{lab:32s} calls={c:6d} {t / 1000:8.1f}ms {100 * t / tot:5.1f}% mean={t / c:6.1f}us")
