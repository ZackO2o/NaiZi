#!/usr/bin/env bash
# NaiZi Strict 0-Spill SASS Register Audit Gate (cuobjdump --dump-resource-usage).
# Exits 0 iff EVERY compiled CUDA device kernel in the binary has STACK:0 and LOCAL:0.
# Usage:
#   bash scripts/audit_sass.sh [path/to/naizi]
set -euo pipefail

BINARY="${1:-target/release/naizi}"
CUOBJDUMP="$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)"
if [[ ! -x "$CUOBJDUMP" ]]; then
  echo "[audit_sass] ERROR: cuobjdump not found at $CUOBJDUMP" >&2
  exit 2
fi
if [[ ! -f "$BINARY" ]]; then
  echo "[audit_sass] ERROR: binary not found: $BINARY" >&2
  exit 2
fi

"$CUOBJDUMP" --dump-resource-usage "$BINARY" 2>/dev/null | awk -v bin="$BINARY" '
  /^Function / {
    fname = $0
    sub(/^Function[[:space:]]+/, "", fname)
    sub(/:[[:space:]]*$/, "", fname)
    next
  }
  /REG:[0-9]+[[:space:]]+STACK:[0-9]+[[:space:]]+SHARED:[0-9]+[[:space:]]+LOCAL:[0-9]+/ {
    reg = stack = shared = local_m = 0
    for (i = 1; i <= NF; i++) {
      if ($i ~ /^REG:/)    { v = $i; sub(/^REG:/, "", v);    reg = v + 0 }
      if ($i ~ /^STACK:/)  { v = $i; sub(/^STACK:/, "", v);  stack = v + 0 }
      if ($i ~ /^SHARED:/) { v = $i; sub(/^SHARED:/, "", v); shared = v + 0 }
      if ($i ~ /^LOCAL:/)  { v = $i; sub(/^LOCAL:/, "", v);  local_m = v + 0 }
    }
    kernels++
    if (reg > max_reg) max_reg = reg
    if (stack > 0 || local_m > 0) {
      spills++
      if (spills <= 20) {
        printf "  SPILL: %s REG:%d STACK:%d SHARED:%d LOCAL:%d\n", fname, reg, stack, shared, local_m > "/dev/stderr"
      }
    }
  }
  END {
    if (kernels == 0) {
      printf "[audit_sass] ERROR: No CUDA kernels found in %s\n", bin > "/dev/stderr"
      exit 2
    }
    printf "[audit_sass] binary=%s kernels=%d spills=%d max_reg=%d\n", bin, kernels, spills + 0, max_reg
    if (spills > 0) exit 1
    exit 0
  }
'

# Also guard against CUDA 13.5 sm_121a ptxas mis-allocating odd uniform register pairs in LDGSTS/LDG desc[UR<odd>] (Xid 13),
# and confirm L2::evict_first cache-policy descriptors (0x120) were not silently optimized away!
NVD="$(command -v nvdisasm || find /usr/local/cuda* -maxdepth 2 -name nvdisasm 2>/dev/null | head -n 1 || true)"
if [[ -n "$NVD" ]]; then
  SASS_OUT="$(PATH="$(dirname "$NVD"):$PATH" "$CUOBJDUMP" --dump-sass "$BINARY" 2>/dev/null)"
  ODD_UR="$(printf '%s\n' "$SASS_OUT" | awk '
    /Function :/ { fn=$0 }
    /desc\[UR[0-9]*[13579]\]/ { print fn " >>> " $0 }
  ')"
  if [[ -n "$ODD_UR" ]]; then
    echo "[audit_sass] ERROR: Detected illegal odd desc[URn] (sm_121a Xid 13 ptxas bug):" >&2
    echo "$ODD_UR" >&2
    exit 1
  fi
  EF_CNT="$(printf '%s\n' "$SASS_OUT" | awk '/UMOV UR[0-9]+, 0x120 / { c++ } END { print c + 0 }')"
  if [[ "$EF_CNT" -eq 0 ]]; then
    echo "[audit_sass] ERROR: No L2::evict_first policy (0x120) found in SASS — ptxas dropped cache hints!" >&2
    exit 1
  fi
  echo "[audit_sass] sm_121a desc[UR<even>] + L2::evict_first (0x120 x $EF_CNT) check: PASS"
fi
