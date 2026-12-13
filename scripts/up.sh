#!/bin/bash
# Start the GPU box, creating it from the launch template if it doesn't exist yet.
# On-Demand only.
#   scripts/up.sh                                  # tries g6.xlarge, then g6.2xlarge (same L4 GPU)
#   scripts/up.sh --type g6.xlarge,g5.xlarge       # instance types to try, in order
# Type only applies when creating; an existing (stopped) instance is just started.
source "$(dirname "$0")/_common.sh"
TYPES="g6.xlarge,g6.2xlarge"
while [ $# -gt 0 ]; do
  case "$1" in
    --type) TYPES="$2"; shift ;;
    *) echo "unknown arg $1" >&2; exit 1 ;;
  esac; shift
done

ID=$(instance_id)
if [ -n "$ID" ]; then
  STATE=$(instance_state "$ID")
  echo "Found $ID ($STATE)"
  [ "$STATE" = stopping ] && aws ec2 wait instance-stopped --instance-ids "$ID"
  [ "$STATE" != running ] && aws ec2 start-instances --instance-ids "$ID" >/dev/null
else
  LT=$(stack_output LaunchTemplateId)
  ARGS=(--launch-template "LaunchTemplateId=$LT,Version=\$Latest"
        --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=inferlearn},{Key=Name,Value=inferlearn-gpu}]" "ResourceType=volume,Tags=[{Key=Project,Value=inferlearn}]"
        --query 'Instances[0].InstanceId' --output text)
  SUBNETS=$(stack_output SubnetIds | tr "," " ")
  ERR=$(mktemp); ID=""
  # GPU capacity comes and goes per AZ and per type: try every type x AZ in order.
  for T in $(echo "$TYPES" | tr ',' ' '); do
    for SUBNET in $SUBNETS; do
      printf "Trying %-12s %s ... " "$T" "$SUBNET"
      if ID=$(aws ec2 run-instances "${ARGS[@]}" --instance-type "$T" --subnet-id "$SUBNET" 2>"$ERR"); then
        echo "ok"; break 2
      fi
      ID=""
      if grep -q InsufficientInstanceCapacity "$ERR"; then echo "no capacity"
      else echo "error"; cat "$ERR" >&2; exit 1; fi   # quota/permission errors: stop, don't keep trying
    done
  done
  [ -n "$ID" ] || { echo "No capacity for [$TYPES] in any AZ. Try again later or add types with --type." >&2; exit 1; }
  echo "Created $ID (first boot runs setup: give it ~3 min before connecting)"
fi

aws ec2 wait instance-running --instance-ids "$ID"
aws ec2 describe-instances --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text
echo "Running. Connect with scripts/connect.sh (SSM agent may need ~1 min)."
