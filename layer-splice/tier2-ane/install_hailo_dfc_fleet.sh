#!/usr/bin/env bash
# Idempotent fleet installer for Hailo Dataflow Compiler (5.3.0 x86_64 wheel),
# Tier-2 ONNX -> Hailo-10H HEF compiler, and Spark hailo-hub hot-loader.
#
# Usage:
#   ./install_hailo_dfc_fleet.sh /path/to/hailo_dataflow_compiler-5.3.0-cp311-cp311-linux_x86_64.whl
#
# Options:
#   --hosts "x86-host-1 x86-host-2"   (or HAILO_DFC_HOSTS env var)
#   --compile-host x86-host-1         (or HAILO_DFC_COMPILE_HOST env var)
#   --spark-host target-arm64-host    (or HAILO_DFC_TARGET_HOST env var)
#   --no-cache-hosts "low-disk-host"  (or HAILO_DFC_NO_CACHE_HOSTS env var)
#   --staging-dir "$HOME/.cache/hailo-dfc/staging"
#   --spark-models-dir "$HOME/.local/share/hailo-hub/models"
#   --hub-sock /tmp/hailo-hub.sock
#   --skip-deploy
#   --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHEEL_PATH=""
FLEET_HOSTS="${HAILO_DFC_HOSTS:-}"
COMPILE_HOST="${HAILO_DFC_COMPILE_HOST:-}"
SPARK_HOST="${HAILO_DFC_TARGET_HOST:-}"
NO_CACHE_HOSTS="${HAILO_DFC_NO_CACHE_HOSTS:-}"
STAGING_DIR="${HAILO_DFC_STAGING_DIR:-${HOME}/.cache/hailo-dfc/staging}"
SPARK_MODELS_DIR="${HAILO_HUB_MODELS_DIR:-~/.local/share/hailo-hub/models}"
HUB_SOCK="/tmp/hailo-hub.sock"
SKIP_DEPLOY=0
DRY_RUN=0

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hosts) FLEET_HOSTS="$2"; shift 2 ;;
    --compile-host) COMPILE_HOST="$2"; shift 2 ;;
    --spark-host|--target-host) SPARK_HOST="$2"; shift 2 ;;
    --no-cache-hosts) NO_CACHE_HOSTS="$2"; shift 2 ;;
    --staging-dir) STAGING_DIR="$2"; shift 2 ;;
    --spark-models-dir) SPARK_MODELS_DIR="$2"; shift 2 ;;
    --hub-sock) HUB_SOCK="$2"; shift 2 ;;
    --skip-deploy) SKIP_DEPLOY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -n "$WHEEL_PATH" ]]; then
        echo "unexpected extra argument: $1" >&2
        exit 2
      fi
      WHEEL_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "$WHEEL_PATH" ]]; then
  echo "error: provide the path to the downloaded hailo_dataflow_compiler-5.3.0-*.whl" >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$WHEEL_PATH" ]]; then
  echo "error: wheel file not found: $WHEEL_PATH" >&2
  exit 1
fi

WHEEL_NAME="$(basename "$WHEEL_PATH")"
if [[ "$WHEEL_NAME" != hailo_dataflow_compiler-*.whl ]]; then
  echo "error: expected hailo_dataflow_compiler-*.whl, got $WHEEL_NAME" >&2
  exit 1
fi

if [[ -z "$FLEET_HOSTS" ]]; then
  echo "error: specify x86 build hosts via --hosts or HAILO_DFC_HOSTS" >&2
  usage >&2
  exit 2
fi

if [[ -z "$COMPILE_HOST" ]]; then
  COMPILE_HOST="$(awk '{print $1}' <<<"$FLEET_HOSTS")"
fi

if [[ "$SKIP_DEPLOY" -eq 0 && -z "$SPARK_HOST" ]]; then
  echo "error: specify target Hailo-10H host via --target-host/--spark-host or HAILO_DFC_TARGET_HOST (or pass --skip-deploy)" >&2
  usage >&2
  exit 2
fi

echo "==> Installing $WHEEL_NAME into ~/.local/share/hailo-dfc-venv across: $FLEET_HOSTS"
for host in $FLEET_HOSTS; do
  echo "--- [$host] syncing wheel & installing DFC ---"
  EXTRA_PIP_FLAGS=""
  if [[ " ${NO_CACHE_HOSTS} " == *" ${host} "* ]]; then
    EXTRA_PIP_FLAGS="--no-cache"
  fi
  run_cmd ssh -o BatchMode=yes "$host" "mkdir -p ~/.local/share ~/.cache/hailo-dfc/wheels"
  run_cmd scp -q "$WHEEL_PATH" "${host}:~/.cache/hailo-dfc/wheels/${WHEEL_NAME}"
  run_cmd ssh -o BatchMode=yes "$host" bash -s -- "$WHEEL_NAME" "$EXTRA_PIP_FLAGS" <<'REMOTE_INSTALL'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
WHEEL_NAME="$1"
EXTRA_PIP_FLAGS="${2:-}"
uv venv --python 3.11 --allow-existing "$HOME/.local/share/hailo-dfc-venv"
# shellcheck disable=SC2086
uv pip install $EXTRA_PIP_FLAGS --python "$HOME/.local/share/hailo-dfc-venv/bin/python" \
  onnx numpy scipy protobuf \
  "$HOME/.cache/hailo-dfc/wheels/${WHEEL_NAME}"
"$HOME/.local/share/hailo-dfc-venv/bin/python" -c "import hailo_sdk_client as h; print('hailo_sdk_client OK:', getattr(h, '__version__', 'installed'))"
REMOTE_INSTALL
done

echo "==> Staging Tier-2 compiler code & ONNX/calibration inputs on $COMPILE_HOST"
REMOTE_ROOT="~/.cache/hailo-dfc/work"
REMOTE_WORK="${REMOTE_ROOT}/tier2-ane"
REMOTE_RECEIPTS="${REMOTE_ROOT}/receipts"
REMOTE_STAGING="~/.cache/hailo-dfc/staging"
REMOTE_HEFS="~/.cache/hailo-dfc/staging/hefs"

run_cmd ssh -o BatchMode=yes "$COMPILE_HOST" "mkdir -p ${REMOTE_WORK}/tier2_ane ${REMOTE_RECEIPTS} ${REMOTE_STAGING} ${REMOTE_HEFS}"
run_cmd scp -q "${SCRIPT_DIR}/hailo_policy.py" "${COMPILE_HOST}:${REMOTE_WORK}/"
run_cmd scp -q -r "${SCRIPT_DIR}/tier2_ane" "${COMPILE_HOST}:${REMOTE_WORK}/"
if [[ -d "${SCRIPT_DIR}/../receipts" ]]; then
  run_cmd scp -q "${SCRIPT_DIR}/../receipts"/*.jsonl "${COMPILE_HOST}:${REMOTE_RECEIPTS}/" 2>/dev/null || true
fi
if [[ -d "$STAGING_DIR" && -f "${STAGING_DIR}/manifest.json" ]]; then
  run_cmd scp -q "${STAGING_DIR}"/*.onnx "${STAGING_DIR}"/*.npy "${STAGING_DIR}/manifest.json" "${COMPILE_HOST}:${REMOTE_STAGING}/"
fi

echo "==> Compiling tier2_tile, coda_kv_scorer, tier2_temporal_arbiter to Hailo-10H .hef on $COMPILE_HOST"
run_cmd ssh -o BatchMode=yes "$COMPILE_HOST" bash -s <<'REMOTE_COMPILE'
set -euo pipefail
cd "$HOME/.cache/hailo-dfc/work/tier2-ane"
"$HOME/.local/share/hailo-dfc-venv/bin/python" hailo_policy.py \
  --compile-all "$HOME/.cache/hailo-dfc/staging/hefs" \
  --staging-dir "$HOME/.cache/hailo-dfc/staging"
ls -lh "$HOME/.cache/hailo-dfc/staging/hefs"/*.hef
REMOTE_COMPILE

LOCAL_HEFS="${STAGING_DIR}/hefs"
run_cmd mkdir -p "$LOCAL_HEFS"
run_cmd scp -q "${COMPILE_HOST}:${REMOTE_HEFS}"/* "${LOCAL_HEFS}/"

if [[ "$SKIP_DEPLOY" -eq 1 ]]; then
  echo "==> --skip-deploy set; compiled HEFs saved locally at $LOCAL_HEFS"
  exit 0
fi

echo "==> Deploying compiled HEFs to ${SPARK_HOST}:${SPARK_MODELS_DIR}"
run_cmd ssh -o BatchMode=yes "$SPARK_HOST" "mkdir -p ${SPARK_MODELS_DIR}"
run_cmd scp -q "${LOCAL_HEFS}"/*.hef "${LOCAL_HEFS}"/*.json "${SPARK_HOST}:${SPARK_MODELS_DIR}/"

echo "==> Hot-loading compiled HEFs into ${SPARK_HOST} hailo-hub (${HUB_SOCK}) via CMD_LOAD"
run_cmd ssh -o BatchMode=yes "$SPARK_HOST" python3 - "$HUB_SOCK" "$SPARK_MODELS_DIR" <<'SPARK_LOAD'
import os
from pathlib import Path
import socket
import struct
import sys

CMD_LIST = 0
CMD_LOAD = 3
REQ_HDR = struct.Struct('<BHI')
RESP_HDR = struct.Struct('<BII')

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError('hailo-hub truncated response')
        buf.extend(chunk)
    return bytes(buf)

def hub_req(sock_path, cmd, slot='', payload=b''):
    slot_b = slot.encode('utf-8')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(30.0)
        s.connect(sock_path)
        s.sendall(REQ_HDR.pack(cmd, len(slot_b), len(payload)) + slot_b + payload)
        status, out_len, infer_us = RESP_HDR.unpack(recv_exact(s, RESP_HDR.size))
        body = recv_exact(s, out_len)
    if status != 0:
        raise RuntimeError(f'hailo-hub cmd={cmd} slot={slot} failed status={status}: {body.decode("utf-8", "replace")}')
    return body, infer_us

sock_path = sys.argv[1]
models_dir = Path(os.path.expanduser(sys.argv[2]))
for slot in ('tier2_tile', 'coda_kv_scorer', 'tier2_temporal_arbiter'):
    hef_path = models_dir / f'{slot}.hef'
    if not hef_path.is_file():
        raise FileNotFoundError(hef_path)
    out, us = hub_req(sock_path, CMD_LOAD, slot, f'{os.fspath(hef_path)}|float32|float32'.encode('utf-8'))
    print(f'loaded {slot} ({us} us): {out.decode("utf-8", "replace").strip()}')

status_raw, _ = hub_req(sock_path, CMD_LIST)
print('hailo-hub slots:', status_raw.decode('utf-8', 'replace').strip())
SPARK_LOAD

echo "==> Done! All 3 Tier-2 HEFs compiled, deployed to ${SPARK_HOST}, and hot-loaded."
