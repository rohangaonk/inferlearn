#!/bin/bash
# End of day: copy ~/inferlearn/results on the instance to S3, then terminate the instance and delete its disk.
#   scripts/down.sh            # sync, confirm, terminate
#   scripts/down.sh --yes      # no confirmation prompt
# Anything outside ~/inferlearn/results (code changes, downloaded models, installed packages) is lost:
# edit code on the Mac and use scripts/push.sh, never only on the box.
source "$(dirname "$0")/_common.sh"
require_instance
BUCKET=$(stack_output BucketName)
STATE=$(instance_state "$ID")

if [ "$STATE" = running ]; then
  wait_ssm "$ID"
  echo "Syncing ~/inferlearn/results on $ID -> s3://$BUCKET/results/ ..."
  if ! run_remote "$ID" "if [ -d /home/ubuntu/inferlearn/results ]; then aws s3 sync /home/ubuntu/inferlearn/results s3://$BUCKET/results/ --no-progress && echo synced; else echo 'no ~/inferlearn/results, nothing to sync'; fi"; then
    echo "Sync did NOT succeed. Not terminating. Check the error above." >&2
    exit 1
  fi
else
  echo "WARNING: $ID is $STATE, so ~/inferlearn/results could not be synced to S3."
  echo "Run scripts/up.sh and then scripts/down.sh to sync first, or terminate anyway and lose it."
fi

if [ "${1:-}" != --yes ]; then
  read -r -p "Terminate $ID and delete its disk? [y/N] " ok
  [ "$ok" = y ] || exit 1
fi
aws ec2 terminate-instances --instance-ids "$ID" >/dev/null
echo "Terminating $ID ..."
aws ec2 wait instance-terminated --instance-ids "$ID" && echo "Terminated. Results are in s3://$BUCKET/results/ (scripts/pull-results.sh copies them to the Mac)"
