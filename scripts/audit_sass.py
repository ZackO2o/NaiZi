#!/usr/bin/env python3
"""NaiZi Strict 0-Spill SASS Register Audit Gate (cuobjdump --dump-resource-usage).

Exits 0 iff EVERY compiled CUDA device kernel in the binary has STACK:0 and LOCAL:0.
Usage:
    python3 scripts/audit_sass.py [path/to/naizi]
"""
import re
import shutil
import subprocess
import sys


def main() -> int:
    binary = sys.argv[1] if len(sys.argv) > 1 else "target/release/naizi"
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", binary],
        text=True,
        errors="ignore",
    )
    funcs = re.findall(
        r"Function\s+([^\n]+?):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        out,
    )
    if not funcs:
        print(f"[audit_sass] ERROR: No CUDA kernels found in {binary}", file=sys.stderr)
        return 2
    spills = [(f, int(r), int(st), int(sh), int(lo)) for (f, r, st, sh, lo) in funcs if int(st) > 0 or int(lo) > 0]
    max_reg = max(int(r) for (_, r, _, _, _) in funcs)
    print(f"[audit_sass] binary={binary} kernels={len(funcs)} spills={len(spills)} max_reg={max_reg}")
    for name, reg, stack, shared, local in spills[:20]:
        print(f"  SPILL: {name} REG:{reg} STACK:{stack} SHARED:{shared} LOCAL:{local}", file=sys.stderr)
    return 0 if not spills else 1


if __name__ == "__main__":
    raise SystemExit(main())
