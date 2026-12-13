#!/bin/bash
# Forward a port from the GPU box to localhost (default 8000, the vLLM/SGLang API port).
#   scripts/tunnel.sh [remote_port] [local_port]
source "$(dirname "$0")/_common.sh"
require_instance
REMOTE=${1:-8000}; LOCAL=${2:-$REMOTE}
echo "localhost:$LOCAL -> $ID:$REMOTE  (Ctrl-C to close)"
aws ssm start-session --target "$ID" --document-name AWS-StartPortForwardingSession \
  --parameters "portNumber=$REMOTE,localPortNumber=$LOCAL"
