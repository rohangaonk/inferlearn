#!/bin/bash
# Get a fresh box ready: push the repo, install vLLM + bench env, fetch the model, smoke test.
# Output streams live (~10 min the first time, less when the model is already cached in S3).
# If the connection drops, rerun it: every step skips work that's already done.
#   scripts/setup.sh                      # Qwen/Qwen3-8B
#   scripts/setup.sh Qwen/Qwen3-4B
#   VLLM_VERSION=0.11.0 SMOKE=0 scripts/setup.sh
source "$(dirname "$0")/_common.sh"
MODEL=${1:-Qwen/Qwen3-8B}
[[ "$MODEL" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || { echo "model should look like org/name, got '$MODEL'" >&2; exit 1; }
[[ "${VLLM_VERSION:-}" =~ ^[0-9a-z.+-]*$ ]] || { echo "bad VLLM_VERSION" >&2; exit 1; }
require_running
"$(dirname "$0")/push.sh"
BUCKET=$(stack_output BucketName)

CMD="sudo -iu ubuntu env INFERLEARN_BUCKET=$BUCKET VLLM_VERSION=${VLLM_VERSION:-} SMOKE=${SMOKE:-1} bash /home/ubuntu/inferlearn/remote/setup.sh $MODEL"
aws ssm start-session --target "$ID" --document-name AWS-StartInteractiveCommand \
  --parameters "$(python3 -c 'import json,sys; print(json.dumps({"command": [sys.argv[1]]}))' "$CMD")"
