#!/bin/bash
# Copy results from S3 to ./results on the Mac (what scripts/down.sh saved, from every day so far).
source "$(dirname "$0")/_common.sh"
BUCKET=$(stack_output BucketName)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
aws s3 sync "s3://$BUCKET/results/" "$ROOT/results/" --no-progress
echo "-> $ROOT/results/"
