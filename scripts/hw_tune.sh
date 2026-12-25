#!/usr/bin/env bash
# NaiZi Unified — GB10 UMA + ConnectX-7 RoCEv2 Hardware Tuning Script (TP1 / TP2 / TP4 / TP8)
# Run as root on each DGX Spark (GB10) node before launching the cluster.
#
# Usage:
#   sudo ./scripts/hw_tune.sh              # Thermally stable 24/7 mode (default)
#   sudo ./scripts/hw_tune.sh --max-clock  # Peak benchmark clock lock (2400 MHz)
#   sudo ./scripts/hw_tune.sh --unlock     # Reset GPU clocks to driver default
set -euo pipefail

CLOCK_MODE="${1:-stable}"
CLOCK_RANGE="2200,2200"
case "$CLOCK_MODE" in
  --max-clock) CLOCK_RANGE="2400,2400" ;;
  --unlock)    CLOCK_RANGE="unlock" ;;
  *)           CLOCK_RANGE="2200,2200" ;;
esac

# 1. GB10 Unified Memory / ATS VM tuning (prevents false OOMs, kswapd storms & 64KB page-cache bloat)
sysctl -w vm.min_free_kbytes=524288 >/dev/null 2>&1 || true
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

# 2. Disable NVMe APST deep sleep (eliminates 8.5 ms wakeup cliffs on O_DIRECT Engram & L3 KV)
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme0 /dev/nvme1; do
    [[ -e "$dev" ]] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi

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

# 4. Jumbo frames (MTU 9000 -> active_mtu 4096) on ConnectX-7 RoCEv2 NICs
for iface in $(ls /sys/class/net/ 2>/dev/null | grep -E '^en(p1s0f|P2p1s0f)' || true); do
  ip link set dev "$iface" mtu 9000 2>/dev/null || true
done

# 5. Hybrid Grace ARM CPU Governor: performance on RDMA/scheduler cores, powersave on idle cores
for cpu in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [[ -e "$cpu" ]] || continue
  cid=$(basename "$(dirname "$(dirname "$cpu")")" | sed 's/cpu//')
  if (( cid <= 6 || (cid >= 10 && cid <= 14) )); then
    echo performance > "$cpu" 2>/dev/null || true
  else
    echo powersave > "$cpu" 2>/dev/null || true
  fi
done

# 6. GB10 GPU persistence mode & clock policy
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  if [[ "$CLOCK_RANGE" == "unlock" ]]; then
    nvidia-smi -rgc >/dev/null 2>&1 || true
  else
    nvidia-smi -lgc "$CLOCK_RANGE" >/dev/null 2>&1 || true
  fi
fi

echo "[NaiZi hw-tune] Complete (clocks=$CLOCK_RANGE, min_free_kbytes=$(sysctl -n vm.min_free_kbytes 2>/dev/null || echo n/a))."
