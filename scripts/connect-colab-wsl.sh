#!/usr/bin/env bash
set -euo pipefail

cli_root="$HOME/.local/share/spark-colab-cli"
export CLOUDSDK_CONFIG="$cli_root/step19-google-auth"
credential_file="$CLOUDSDK_CONFIG/application_default_credentials.json"
mkdir -p -m 700 "$CLOUDSDK_CONFIG"
umask 077

if [[ "${1:-}" == "--refresh" || ! -s "$credential_file" ]]; then
    "$cli_root/google-cloud-sdk/bin/gcloud" auth application-default login \
        --no-launch-browser --disable-quota-project \
        --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
fi

export GOOGLE_APPLICATION_CREDENTIALS="$credential_file"
"$cli_root/venv/bin/colab" --auth adc --config "$cli_root/step19-sessions.json" usage
