#!/usr/bin/env bash
# NaiZi Unified — 1-Command Cluster Orchestrator (Auto-supports TP1 / TP2 / TP4!)
#
# Quickstart (2-Node TP2):
#   NODE0=192.168.100.10 NODE1=192.168.100.11 ./scripts/launch_cluster.sh up /data/models/model
#
# Quickstart (4-Node TP4):
#   NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
#     ./scripts/launch_cluster.sh up /data/models/model
#
# Subcommands: build | tune | probe | up | status | stop
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CMD="${1:-help}"
MODEL_ARG="${2:-}"

BIN="${NAIZI_BIN:-$ROOT_DIR/target/release/naizi}"
REMOTE_BIN="${NAIZI_REMOTE_BIN:-/usr/local/bin/naizi}"
SSH_USER="${SSH_USER:-root}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new}"

NODE0="${NODE0:-127.0.0.1}"
NODE1="${NODE1:-}"
NODE2="${NODE2:-}"
NODE3="${NODE3:-}"
BIND_IP="${BIND_IP:-$NODE0}"
HTTP_HOST="${HTTP_HOST:-0.0.0.0}"
HTTP_PORT="${HTTP_PORT:-8100}"
CTRL_PORT="${CTRL_PORT:-29600}"
RDMA_PORT="${RDMA_PORT:-29500}"
MAX_SLOTS="${NAIZI_MAX_SLOTS:-}"
MAX_CHUNK="${NAIZI_MAX_CHUNK:-}"
MAX_CTX="${NAIZI_MAX_CTX:-1048576}"
ENGRAM_DIR="${ENGRAM_DIR:-}"
NO_ENGRAM="${NO_ENGRAM:-0}"
LORA_DIR="${LORA_DIR:-}"
MODEL_DIR="${MODEL_ARG:-${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}}"
LOG_DIR="${NAIZI_LOG_DIR:-/var/log/naizi}"

NODES=("$NODE0")
[[ -n "$NODE1" ]] && NODES+=("$NODE1")
[[ -n "$NODE2" ]] && NODES+=("$NODE2")
[[ -n "$NODE3" ]] && NODES+=("$NODE3")
WORLD_SIZE="${#NODES[@]}"

case "$WORLD_SIZE" in
  1) PARALLEL="tp1"; : "${MAX_SLOTS:=16}"; : "${MAX_CHUNK:=16384}" ;;
  2) PARALLEL="${NAIZI_PARALLEL:-tp2}"; : "${MAX_SLOTS:=16}"; : "${MAX_CHUNK:=16384}" ;;
  4) PARALLEL="tp4"; : "${MAX_SLOTS:=32}"; : "${MAX_CHUNK:=32768}" ;;
  *) echo "[NaiZi] ERROR: Unsupported node count $WORLD_SIZE (expected 1, 2, or 4)." >&2; exit 1 ;;
esac

ssh_run() {
  local host="$1"; shift
  if [[ "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
    bash -lc "$*"
  else
    ssh $SSH_OPTS "${SSH_USER}@${host}" "$*"
  fi
}

case "$CMD" in
  build)
    echo "[NaiZi] Building workspace with RUSTFLAGS=-Dwarnings + running 100+ tests + 0-Spill SASS audit..."
    (cd "$ROOT_DIR" && RUSTFLAGS=-Dwarnings cargo test --workspace && RUSTFLAGS=-Dwarnings cargo build --release)
    bash "$SCRIPT_DIR/audit_sass.sh" "$ROOT_DIR/target/release/naizi"
    for ((r=1; r<WORLD_SIZE; r++)); do
      echo "  -> Syncing binary to Rank $r (${NODES[$r]})..."
      scp $SSH_OPTS "$ROOT_DIR/target/release/naizi" "${SSH_USER}@${NODES[$r]}:/usr/local/bin/naizi"
    done
    echo "[NaiZi] Build, audit & sync complete."
    ;;

  tune)
    for ((r=0; r<WORLD_SIZE; r++)); do
      echo "  -> Tuning Rank $r (${NODES[$r]})..."
      scp $SSH_OPTS "$SCRIPT_DIR/hw_tune.sh" "${SSH_USER}@${NODES[$r]}:/tmp/naizi_hw_tune.sh"
      ssh_run "${NODES[$r]}" "bash /tmp/naizi_hw_tune.sh && rm -f /tmp/naizi_hw_tune.sh"
    done
    ;;

  probe)
    for ((r=0; r<WORLD_SIZE; r++)); do
      echo "=== Rank $r (${NODES[$r]}) ==="
      local_bin=$([[ "$r" -eq 0 ]] && echo "$BIN" || echo "$REMOTE_BIN")
      ssh_run "${NODES[$r]}" "$local_bin probe"
    done
    ;;

  up)
    echo "[NaiZi] Launching ${WORLD_SIZE}-node cluster (mode=$PARALLEL, model=$MODEL_DIR, gids=auto)..."
    mkdir -p "$LOG_DIR"
    WORKER_ENGRAM_FLAGS=""
    if [[ -n "$ENGRAM_DIR" ]]; then
      WORKER_ENGRAM_FLAGS="--engram-dir '$ENGRAM_DIR'"
    elif [[ "$NO_ENGRAM" == "1" ]]; then
      WORKER_ENGRAM_FLAGS="--no-engram"
    fi
    for ((r=1; r<WORLD_SIZE; r++)); do
      echo "  -> Starting Rank $r Worker on ${NODES[$r]}..."
      ssh_run "${NODES[$r]}" "mkdir -p '$LOG_DIR'; pkill -x naizi 2>/dev/null || true; sleep 0.3; \
        nohup '$REMOTE_BIN' worker --parallel '$PARALLEL' --rank $r --world-size $WORLD_SIZE --master '$BIND_IP' \
          --ctrl-port '$CTRL_PORT' --rdma-port '$RDMA_PORT' --gids auto \
          --model-dir '$MODEL_DIR' $WORKER_ENGRAM_FLAGS \
          --max-slots '$MAX_SLOTS' --max-chunk '$MAX_CHUNK' --max-comp-len '$MAX_CTX' \
          >'$LOG_DIR/rank${r}.log' 2>&1 </dev/null &"
    done
    sleep 1.5
    EXTRA_FLAGS=""
    if [[ -n "$ENGRAM_DIR" ]]; then
      EXTRA_FLAGS="$EXTRA_FLAGS --engram-dir '$ENGRAM_DIR'"
    elif [[ "$NO_ENGRAM" == "1" ]]; then
      EXTRA_FLAGS="$EXTRA_FLAGS --no-engram"
    fi
    if [[ -n "$LORA_DIR" ]]; then
      EXTRA_FLAGS="$EXTRA_FLAGS --lora-dir '$LORA_DIR'"
    fi
    echo "  -> Starting Rank 0 Head on ${NODE0} (http://${HTTP_HOST}:${HTTP_PORT})..."
    ssh_run "$NODE0" "mkdir -p '$LOG_DIR'; pkill -x naizi 2>/dev/null || true; sleep 0.3; \
      nohup '$BIN' serve --parallel '$PARALLEL' --bind-ip '$BIND_IP' \
        --ctrl-port '$CTRL_PORT' --rdma-port '$RDMA_PORT' --gids auto \
        --model-dir '$MODEL_DIR' $EXTRA_FLAGS \
        --max-slots '$MAX_SLOTS' --max-chunk '$MAX_CHUNK' --max-comp-len '$MAX_CTX' \
        --host '$HTTP_HOST' --port '$HTTP_PORT' \
        >'$LOG_DIR/rank0.log' 2>&1 </dev/null &"
    echo "[NaiZi] Cluster boot initiated. Run '$0 status' to check /health."
    ;;

  status)
    echo "=== HTTP /health (Rank 0: ${NODE0}:${HTTP_PORT}) ==="
    curl -s "http://${NODE0}:${HTTP_PORT}/health" || echo "(not ready)"
    echo ""
    for ((r=0; r<WORLD_SIZE; r++)); do
      echo "=== Node Rank $r (${NODES[$r]}) ==="
      ssh_run "${NODES[$r]}" "free -m | head -n 2; nvidia-smi --query-gpu=temperature.gpu,clocks.gr,power.draw --format=csv,noheader"
    done
    ;;

  stop)
    for ((r=0; r<WORLD_SIZE; r++)); do
      echo "  -> Stopping naizi on Rank $r (${NODES[$r]})..."
      ssh_run "${NODES[$r]}" "pkill -x naizi 2>/dev/null || true"
    done
    echo "[NaiZi] Cluster stopped."
    ;;

  *)
    echo "Usage: NODE0=<ip> [NODE1=<ip> [NODE2=<ip> NODE3=<ip>]] $0 {build|tune|probe|up|status|stop} [model_dir]"
    exit 1
    ;;
esac
