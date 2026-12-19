#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
unset HF_HUB_OFFLINE
exec bash serve_qwen7b.sh "${1:?specify off or on}"
