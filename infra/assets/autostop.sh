#!/bin/bash
# Stops this instance once it has been idle for IDLE_MINUTES.
# "Active" = any GPU above GPU_UTIL_THRESHOLD %, or any SSM session / port-forward, or any SSH login.
# Runs every minute from a systemd timer. Override settings in /etc/inferlearn/autostop.conf
# (e.g. DISABLED=1 for a long unattended benchmark -- the max-uptime Lambda still applies).
set -u
IDLE_MINUTES=30
GPU_UTIL_THRESHOLD=5
DISABLED=0
[ -f /etc/inferlearn/autostop.conf ] && . /etc/inferlearn/autostop.conf
[ "$DISABLED" = "1" ] && exit 0

# /run is a tmpfs, so the timestamp resets on every boot (no shutdown right after a start).
STATE=/run/inferlearn/last_active
mkdir -p /run/inferlearn
now=$(date +%s)
[ -f "$STATE" ] || echo "$now" > "$STATE"

gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -1)
ssm=$(pgrep -c -f ssm-session-worker || true)
ssh=$(who | wc -l)

if [ "${gpu:-0}" -ge "$GPU_UTIL_THRESHOLD" ] || [ "$ssm" -gt 0 ] || [ "$ssh" -gt 0 ]; then
  echo "$now" > "$STATE"
  exit 0
fi

idle_min=$(( (now - $(cat "$STATE")) / 60 ))
if [ "$idle_min" -ge "$IDLE_MINUTES" ]; then
  logger -t inferlearn-autostop "idle for ${idle_min}m (gpu=${gpu:-n/a}%), shutting down"
  shutdown -h now
fi
