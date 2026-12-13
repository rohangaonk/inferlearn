#!/bin/bash
# Show the GPU box's state, type, market and uptime.
source "$(dirname "$0")/_common.sh"
ID=$(instance_id)
[ -n "$ID" ] || { echo "No inferlearn instance."; exit 0; }
aws ec2 describe-instances --instance-ids "$ID" --output table \
  --query 'Reservations[0].Instances[0].{Id:InstanceId,State:State.Name,Type:InstanceType,AZ:Placement.AvailabilityZone,LastStart:LaunchTime}'
