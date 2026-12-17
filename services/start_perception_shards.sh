#!/usr/bin/env bash
# Start the perception service shards (segmentation + stereo depth), one per GPU.
#
#   XINGHAN_PERCEPTION_PYTHON  python of the perception environment        (default: python)
#   XINGHAN_WEIGHTS_ROOT       directory with the SAM 3 / FoundationStereo weights (required)
#   PERCEPTION_GPUS          GPU indices, one shard each                  (default: "0 2 4 6")
#   XINGHAN_PERCEPTION_BASE_PORT  port of shard 0                           (default: 19100)
#   XINGHAN_PERCEPTION_LOG_DIR log directory                                (default: ./perception_logs)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The service is the module `uni_mapx.perception_service` of the policy package.
POLICY_PARENT="${XINGHAN_POLICY_PARENT:-${SCRIPT_DIR}/../policy}"
PY="${XINGHAN_PERCEPTION_PYTHON:-python}"
WEIGHTS_ROOT="${XINGHAN_WEIGHTS_ROOT:?set XINGHAN_WEIGHTS_ROOT to the model weights directory}"
LOG_DIR="${XINGHAN_PERCEPTION_LOG_DIR:-${PWD}/perception_logs}"
BASE_PORT="${XINGHAN_PERCEPTION_BASE_PORT:-19100}"
read -r -a GPUS <<< "${PERCEPTION_GPUS:-0 2 4 6}"
mkdir -p "${LOG_DIR}"

# Refuse to replace an existing service on any of these ports.
for idx in "${!GPUS[@]}"; do
  port=$((BASE_PORT + idx))
  if curl --noproxy '*' -sf --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null; then
    echo "Port ${port} is already serving requests. Select a free base port." >&2
    exit 1
  fi
done

for idx in "${!GPUS[@]}"; do
  gpu="${GPUS[$idx]}"
  port=$((BASE_PORT + idx))
  echo "[perception] starting shard ${idx} on GPU ${gpu} -> 127.0.0.1:${port}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  PYTHONPATH="${POLICY_PARENT}:${PYTHONPATH:-}" \
  setsid "${PY}" -m uni_mapx.perception_service \
    --host 127.0.0.1 --port "${port}" --device cuda:0 \
    --weights-root "${WEIGHTS_ROOT}" \
    </dev/null >"${LOG_DIR}/shard_${idx}_gpu${gpu}.log" 2>&1 &
done

for idx in "${!GPUS[@]}"; do
  port=$((BASE_PORT + idx))
  for attempt in $(seq 1 90); do
    if curl --noproxy '*' -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[perception] shard ${idx} (port ${port}) ready: $(curl --noproxy '*' -s "http://127.0.0.1:${port}/health")"
      break
    fi
    if [[ "${attempt}" == "90" ]]; then
      echo "[perception] shard ${idx} (port ${port}) failed to start; tail of its log:" >&2
      tail -n 30 "${LOG_DIR}/shard_${idx}_gpu${GPUS[$idx]}.log" >&2
      exit 1
    fi
    sleep 2
  done
done
echo "[perception] all ${#GPUS[@]} shards healthy"
