#!/usr/bin/env bash
# Start the LFM3-Audio-2B realtime server for Harold.
#   ./serve.sh            # CPU (fastest on the i5-1038NG7: ~0.9x realtime vs 0.44x on the Iris iGPU)
#   DEVICE=gpu ./serve.sh # Vulkan on the iGPU, to compare
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-models/LFM3-Audio-2B-Q4_K_M.gguf}
MMPROJ=${MMPROJ:-models/mmproj-LFM3-Audio-2B-Q8_0.gguf}
PORT=${PORT:-8080}
DEVICE=${DEVICE:-cpu}

gpu_args=(-ngl 99)
[[ $DEVICE == cpu ]] && gpu_args=(-ngl 0 --device none)

exec llama-server \
  -m "$MODEL" --mmproj "$MMPROJ" \
  --host 127.0.0.1 --port "$PORT" \
  --temp 0 --reasoning off \
  -c 16384 -np 2 \
  "${gpu_args[@]}" "$@"
