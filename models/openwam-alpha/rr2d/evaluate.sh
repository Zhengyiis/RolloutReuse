#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
data=${WAM_DATA:-/root/autodl-tmp/openwam}
ckpt=${CKPT:-$data/checkpoints/OpenWAM-Alpha-Sim-LIBERO}
py=${SERVER_PYTHON:-/root/openwam-policy-env/bin/python}
client=${LIBERO_PYTHON:-$data/libero-env/bin/python}
export LIBERO_PATH=${LIBERO_PATH:-$data/LIBERO}
horizon=${1:-16}
case "$horizon" in 8|16|32) ;; *) echo "Expected horizon 8, 16 or 32"; exit 2;; esac
run=${2:-$data/rr-h$horizon}
mkdir "$run"
run=$(cd "$run" && pwd)
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 OPENWAM_COMPILE_BLOCKS=0
export PYTHONPATH="$PWD:$LIBERO_PATH:${PYTHONPATH:-}"
port=$("$py" -c 'import socket,sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
    print(sock.getsockname()[1])' "${PORT:-0}")
export RR_LOG="$run/decisions.jsonl"
export RR_MODE=${RR_MODE:-baseline}
echo "$horizon" > "$run/horizon.txt"
git rev-parse HEAD > "$run/revision.txt"
"$py" -m rr2d.serve --ckpt-dir "$ckpt" --ckpt-name "${CKPT_NAME:-checkpoint_step_10690.safetensors}" \
  --host 127.0.0.1 --port "$port" --denoise-steps 10 --denoise-mode sync --inference-mode sync \
  --inference-horizon "$horizon" --compile-enabled false optimization.dit_cache.enabled=false \
  optimization.prompt_embed_cache.enabled=true optimization.decode_video=false >"$run/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for ((i=0;i<600;i++)); do
  if ! kill -0 "$pid" 2>/dev/null; then tail -40 "$run/server.log"; exit 1; fi
  if (echo >/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then break; fi
  sleep 2
done
unset ROLLOUTREUSE_CAPTURE
RR_CLIENT_LOG="$run/client-latency.jsonl" "$client" -m rr2d.client --config benchmarks/libero/policy_config.yml \
  --host 127.0.0.1 --port "$port" --suite "${SUITE:-libero_spatial}" --task-id "${TASK_ID:-0}" \
  --num-trials "${EPISODES:-2}" --result-dir "$run" | tee "$run/client.log"
