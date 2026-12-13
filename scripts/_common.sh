# Shared helpers for scripts/. Source, don't run.
set -euo pipefail
export AWS_REGION="${AWS_REGION:-us-east-1}"
STACK=Inferlearn

stack_output() {
  aws cloudformation describe-stacks --stack-name "$STACK" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

# Prints the id of the (non-terminated) inferlearn instance, or nothing.
instance_id() {
  aws ec2 describe-instances \
    --filters Name=tag:Project,Values=inferlearn \
              Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[0].Instances[0].InstanceId' --output text | grep -v None || true
}

instance_state() {
  aws ec2 describe-instances --instance-ids "$1" \
    --query 'Reservations[0].Instances[0].State.Name' --output text
}

require_instance() {
  ID=$(instance_id)
  [ -n "$ID" ] || { echo "No inferlearn instance. Create one with scripts/up.sh" >&2; exit 1; }
}

require_running() {
  require_instance
  [ "$(instance_state "$ID")" = running ] || { echo "$ID is not running. Start it with scripts/up.sh" >&2; exit 1; }
}

# Wait until the SSM agent on the instance is reachable (takes ~1 min after a launch).
wait_ssm() {
  local status
  for _ in $(seq 36); do
    status=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$1" \
      --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null || true)
    [ "$status" = Online ] && return 0
    echo "waiting for SSM agent on $1 ..." >&2; sleep 5
  done
  echo "SSM agent on $1 not reachable after 3 min" >&2; return 1
}

# Run a shell command on the instance as root (non-interactive), print its output,
# and return non-zero if it failed.   run_remote <instance-id> "<command>"
run_remote() {
  local params cid status
  params=$(python3 -c 'import json,sys; print(json.dumps({"commands": [sys.argv[1]], "executionTimeout": ["3600"]}))' "$2")
  cid=$(aws ssm send-command --instance-ids "$1" --document-name AWS-RunShellScript \
    --parameters "$params" --query Command.CommandId --output text)
  while :; do
    status=$(aws ssm get-command-invocation --command-id "$cid" --instance-id "$1" \
      --query Status --output text 2>/dev/null || echo Pending)
    case "$status" in Pending|InProgress|Delayed) sleep 3 ;; *) break ;; esac
  done
  aws ssm get-command-invocation --command-id "$cid" --instance-id "$1" \
    --query '[StandardOutputContent,StandardErrorContent]' --output text
  [ "$status" = Success ]
}
