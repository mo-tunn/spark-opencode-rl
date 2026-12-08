#!/usr/bin/env bash
set -euo pipefail
root="$HOME/.local/share/spark-colab-cli"
export GOOGLE_APPLICATION_CREDENTIALS="$root/step19-google-auth/application_default_credentials.json"
exec "$root/venv/bin/colab" --auth adc --config "$root/step19-sessions.json" "$@"
