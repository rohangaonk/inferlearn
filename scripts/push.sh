#!/bin/bash
# Copy this repo from the Mac to ~/inferlearn on the instance, via S3.
# The Mac is the source of truth: edit here, push, run there. Files you edit on the box are
# overwritten by the next push, and lost at scripts/down.sh unless they're under results/.
source "$(dirname "$0")/_common.sh"
require_running
wait_ssm "$ID"
BUCKET=$(stack_output BucketName)
ROOT=$(cd "$(dirname "$0")/.." && pwd)

echo "Mac -> s3://$BUCKET/code/"
aws s3 sync "$ROOT" "s3://$BUCKET/code/" --delete --no-progress \
  --exclude '.git/*' --exclude '*node_modules/*' --exclude '*cdk.out/*' --exclude '*.venv/*' \
  --exclude '*__pycache__/*' --exclude '*.ipynb_checkpoints/*' --exclude '*.DS_Store' \
  --exclude 'results/*' --exclude '.env'

echo "s3://$BUCKET/code/ -> $ID:~/inferlearn"
# --delete on the box too, but results/ and .venv/ there are never touched.
run_remote "$ID" "sudo -u ubuntu -H aws s3 sync s3://$BUCKET/code/ /home/ubuntu/inferlearn/ --delete --no-progress --exclude 'results/*' --exclude '.venv/*' && find /home/ubuntu/inferlearn -name '*.sh' -exec chmod +x {} + && echo pushed"
