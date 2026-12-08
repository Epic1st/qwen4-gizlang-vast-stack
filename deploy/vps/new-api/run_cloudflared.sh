#!/usr/bin/env bash
set -euo pipefail
set -a
source /opt/new-api/cloudflared.env
set +a
exec /usr/local/bin/cloudflared tunnel --no-autoupdate --logfile /opt/new-api/logs/cloudflared.log run --token "${TUNNEL_TOKEN}"
