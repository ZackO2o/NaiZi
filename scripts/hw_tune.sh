#!/usr/bin/env bash
# NaiZi Unified — GB10 UMA + ConnectX-7 RoCEv2 Hardware Tuning Script (TP1 / TP2 / TP4 / TP8)
# Run as root on each DGX Spark (GB10) node before launching the cluster.
#
# Usage:
#   sudo ./scripts/hw_tune.sh                       # Thermally stable 2200 MHz lock; preserves existing NIC MTU
#   sudo ./scripts/hw_tune.sh --mtu 9000            # Also set & verify jumbo MTU 9000 on CX-7 RoCEv2 NICs
#   sudo ./scripts/hw_tune.sh --max-clock           # Peak benchmark clock lock (2400 MHz)
#   sudo ./scripts/hw_tune.sh --unlock              # Reset GPU clocks to driver default
#   NAIZI_HW_TUNE_MTU=9000 sudo -E ./scripts/hw_tune.sh
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

CLOCK_MODE="stable"
TARGET_MTU="${NAIZI_HW_TUNE_MTU:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-clock) CLOCK_MODE="max-clock"; shift ;;
    --unlock)    CLOCK_MODE="unlock"; shift ;;
    --mtu)
      if [[ $# -lt 2 ]]; then
        echo "[NaiZi hw-tune] ERROR: --mtu requires a numeric value (e.g. --mtu 9000)" >&2
        exit 2
      fi
      TARGET_MTU="$2"; shift 2 ;;
    --mtu=*)
      TARGET_MTU="${1#--mtu=}"; shift ;;
    -h|--help)
      echo "Usage: $0 [--max-clock|--unlock] [--mtu <576..9216>]"
      exit 0 ;;
    *)
      echo "[NaiZi hw-tune] ERROR: unknown option '$1'" >&2
      exit 2 ;;
  esac
done

if [[ -n "$TARGET_MTU" ]]; then
  if ! [[ "$TARGET_MTU" =~ ^[0-9]+$ ]] || (( TARGET_MTU < 576 || TARGET_MTU > 9216 )); then
    echo "[NaiZi hw-tune] ERROR: invalid MTU '$TARGET_MTU' (expected integer 576..9216)" >&2
    exit 2
  fi
fi

CLOCK_RANGE="2200,2200"
case "$CLOCK_MODE" in
  max-clock) CLOCK_RANGE="2400,2400" ;;
  unlock)    CLOCK_RANGE="unlock" ;;
  *)         CLOCK_RANGE="2200,2200" ;;
esac

# 1. GB10 Unified Memory / ATS VM tuning (prevents false OOMs, kswapd storms, watermark boost loss & 64KB page-cache bloat)
sysctl -w vm.min_free_kbytes=524288 >/dev/null 2>&1 || true
sysctl -w vm.watermark_boost_factor=0 >/dev/null 2>&1 || true
sysctl -w vm.watermark_scale_factor=10 >/dev/null 2>&1 || true
sysctl -w vm.vfs_cache_pressure=200 >/dev/null 2>&1 || true
sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
sysctl -w vm.dirty_bytes=268435456 >/dev/null 2>&1 || true
sysctl -w vm.dirty_background_bytes=67108864 >/dev/null 2>&1 || true
sysctl -w net.ipv4.tcp_keepalive_time=60 >/dev/null 2>&1 || true
sysctl -w net.ipv4.tcp_keepalive_intvl=10 >/dev/null 2>&1 || true
sysctl -w net.ipv4.tcp_keepalive_probes=6 >/dev/null 2>&1 || true
if [[ -f /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true
fi

# 2. Disable NVMe APST deep sleep & block-layer iostats overhead (eliminates 8.5 ms wakeup cliffs & atomic stat contention on O_DIRECT Engram/KV)
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme0 /dev/nvme1; do
    [[ -e "$dev" ]] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi
for ios in /sys/block/nvme*/queue/iostats; do
  [[ -f "$ios" ]] && echo 0 > "$ios" 2>/dev/null || true
done

# 3. ConnectX-7 PCIe MaxReadReq -> 4096B (eliminates small-burst PCIe read stalls on 200GbE RoCEv2)
for bdf in $(lspci -D -d 15b3: 2>/dev/null | awk '{print $1}'); do
  devctl=$(setpci -s "$bdf" CAP_EXP+8.w 2>/dev/null || true)
  if [[ -n "$devctl" ]]; then
    val=$(( (0x$devctl & ~0x7000) | 0x5000 ))
    setpci -s "$bdf" CAP_EXP+8.w=$(printf "%04x" "$val") || true
    lnk=$(lspci -vv -s "$bdf" 2>/dev/null | grep -m1 "LnkSta:" | sed 's/^[[:space:]]*//' || true)
    echo "[NaiZi hw-tune] PCIe $bdf MaxReadReq=4096B (DevCtl=$(printf '%04x' "$val")) | $lnk"
  fi
done

# 4. ConnectX-7 RoCEv2 NIC MTU: preserve existing MTU by default (safe for MTU-1500 switched fabrics);
#    when --mtu <val> or NAIZI_HW_TUNE_MTU is set, apply strictly and verify readback via `ip -o link show`.
if [[ -n "$TARGET_MTU" ]]; then
  for iface in $(ls /sys/class/net/ 2>/dev/null | grep -E '^en(p1s0f|P2p1s0f)' || true); do
    ip link set dev "$iface" mtu "$TARGET_MTU"
    actual_mtu=$(ip -o link show dev "$iface" | awk '{for (i=1; i<=NF; i++) if ($i=="mtu") {print $(i+1); exit}}')
    if [[ "$actual_mtu" != "$TARGET_MTU" ]]; then
      echo "[NaiZi hw-tune] ERROR: MTU readback mismatch on $iface (expected=$TARGET_MTU, actual=${actual_mtu:-none})" >&2
      exit 1
    fi
    echo "[NaiZi hw-tune] NIC $iface MTU verified: $actual_mtu"
  done
fi

# 5. Hybrid Grace ARM CPU Governor: performance on RDMA poller (core 5), scheduler, and all
#    Cortex-X925 Engram coordinator/io_uring cores (5..9, 15..19); powersave on remaining idle cores.
for cpu in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [[ -e "$cpu" ]] || continue
  cid=$(basename "$(dirname "$(dirname "$cpu")")" | sed 's/cpu//')
  if (( (cid >= 5 && cid <= 9) || (cid >= 15 && cid <= 19) || cid <= 4 )); then
    echo performance > "$cpu" 2>/dev/null || true
  else
    echo powersave > "$cpu" 2>/dev/null || true
  fi
done

# 5b. Disable deep ARM cpuidle states (latency > 100us, i.e., LPI-2/LPI-3) to prevent GB10 SBSA Generic Watchdog
#     10s timeout hard resets under sustained cluster load.
cpuidle_disabled=0
for st in /sys/devices/system/cpu/cpu[0-9]*/cpuidle/state*; do
  [[ -f "$st/latency" && -f "$st/disable" ]] || continue
  lat=$(cat "$st/latency" 2>/dev/null || echo 0)
  if [[ "$lat" =~ ^[0-9]+$ ]] && (( lat > 100 )); then
    echo 1 > "$st/disable" 2>/dev/null && cpuidle_disabled=$((cpuidle_disabled + 1)) || true
  fi
done
echo "[NaiZi hw-tune] Disabled deep cpuidle states (>100us): $cpuidle_disabled entries"

# 6. GB10 GPU persistence mode, clock policy & EC-mailbox stuck-clock readback check
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  if [[ "$CLOCK_RANGE" == "unlock" ]]; then
    nvidia-smi -rgc >/dev/null 2>&1 || true
  else
    if ! nvidia-smi -lgc "$CLOCK_RANGE" >/dev/null 2>&1; then
      echo "[NaiZi hw-tune] WARNING: nvidia-smi -lgc $CLOCK_RANGE returned non-zero!" >&2
    fi
    cur_clk=$(nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)
    thr=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || echo "n/a")
    echo "[NaiZi hw-tune] GPU clock readback: ${cur_clk} MHz (throttle=${thr})"
    if [[ "$cur_clk" =~ ^[0-9]+$ ]] && (( cur_clk > 0 && cur_clk < 1000 )); then
      echo "[NaiZi hw-tune] WARNING: GPU clock (${cur_clk} MHz) appears stuck in GB10 low-power EC state (<1000 MHz)!" >&2
    fi
  fi
fi

echo "[NaiZi hw-tune] Complete (clocks=$CLOCK_RANGE, mtu=${TARGET_MTU:-preserved}, min_free_kbytes=$(sysctl -n vm.min_free_kbytes 2>/dev/null || echo n/a))."
