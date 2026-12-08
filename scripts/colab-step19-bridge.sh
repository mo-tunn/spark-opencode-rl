#!/usr/bin/env bash
set -euo pipefail
exec "$HOME/.local/share/spark-colab-cli/venv/bin/python" -u scripts/colab_step19_kernel_bridge.py "$@"
