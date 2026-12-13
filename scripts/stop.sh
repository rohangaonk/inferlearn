#!/bin/bash
# Pause the GPU box without deleting it (e.g. a lunch break). Disk is kept;
# you pay only for EBS storage while stopped. End of day: use scripts/down.sh.
source "$(dirname "$0")/_common.sh"
require_instance
aws ec2 stop-instances --instance-ids "$ID" >/dev/null
echo "Stopping $ID ..."
aws ec2 wait instance-stopped --instance-ids "$ID" && echo "Stopped."
