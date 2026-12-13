#!/bin/bash
# Shell on the GPU box as the ubuntu user, over SSM (no SSH keys, no open ports).
source "$(dirname "$0")/_common.sh"
require_instance
aws ssm start-session --target "$ID" \
  --document-name AWS-StartInteractiveCommand --parameters command="sudo -iu ubuntu"
