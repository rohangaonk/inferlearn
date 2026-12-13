#!/bin/bash
# Runs ON the GPU instance (started from the Mac by scripts/setup.sh). Safe to rerun.
# Gets a fresh box ready to serve and benchmark:
#   1. vLLM in its own venv (~/vllm-venv), separate from the benchmark client's env
#   2. the repo's Python env (~/inferlearn/.venv) for bench/
#   3. model weights: from the S3 cache if present, else Hugging Face (then cached to S3)
#   4. environment snapshot -> ~/inferlearn/results/env/ (versions matter when comparing runs)
#   5. smoke test: start vLLM, send one request, stop  (SMOKE=0 to skip)
#
#   remote/setup.sh [hf_model_id]          default Qwen/Qwen3-8B
# Env: INFERLEARN_BUCKET (required), VLLM_VERSION (e.g. 0.11.0; empty = latest), SMOKE=0|1
set -euo pipefail
MODEL=${1:-Qwen/Qwen3-8B}
BUCKET=${INFERLEARN_BUCKET:?INFERLEARN_BUCKET not set}
VLLM_VERSION=${VLLM_VERSION:-}
SMOKE=${SMOKE:-1}
REPO=$HOME/inferlearn
VLLM_VENV=$HOME/vllm-venv
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "Waiting for first-boot setup"
for _ in $(seq 60); do [ -f /var/lib/inferlearn-bootstrap-done ] && break; sleep 5; done
[ -f /var/lib/inferlearn-bootstrap-done ] || { echo "first-boot setup didn't finish; see /var/log/cloud-init-output.log"; exit 1; }
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v aws >/dev/null || sudo snap install aws-cli --classic
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Model weights go on the local NVMe instance store when there is one (g6 has 250 GB).
# It is wiped on stop/terminate, which is fine here, and is much faster than the gp3 root
# volume (125 MB/s by default): model load time is something you'll measure later.
step "Choosing a disk for model weights"
if mountpoint -q /opt/dlami/nvme 2>/dev/null; then
  CACHE=/opt/dlami/nvme/inferlearn
  sudo mkdir -p "$CACHE" && sudo chown "$USER:$USER" "$CACHE"
else
  CACHE=$HOME/cache
  mkdir -p "$CACHE"
fi
echo "$CACHE"
MODEL_DIR=$CACHE/models/$MODEL

step "Installing vLLM ${VLLM_VERSION:-(latest)} into $VLLM_VENV"
[ -d "$VLLM_VENV" ] || uv venv "$VLLM_VENV" --python 3.12
uv pip install --python "$VLLM_VENV" "vllm${VLLM_VERSION:+==$VLLM_VERSION}" --torch-backend=auto

step "Installing the repo's Python env (bench client)"
cd "$REPO" && uv sync --no-default-groups && cd - >/dev/null

step "Fetching $MODEL"
aws configure set default.s3.max_concurrent_requests 64
S3_MODEL=s3://$BUCKET/models/$MODEL
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "already on disk: $MODEL_DIR"
elif aws s3 ls "$S3_MODEL/config.json" >/dev/null 2>&1; then
  echo "from S3 cache: $S3_MODEL"
  time aws s3 sync "$S3_MODEL" "$MODEL_DIR" --no-progress
else
  echo "from Hugging Face (first time for this model), then caching to $S3_MODEL"
  # Gated models (e.g. Llama) need HF_TOKEN set in this shell first.
  HF=$VLLM_VENV/bin/hf; [ -x "$HF" ] || HF=$VLLM_VENV/bin/huggingface-cli
  time "$HF" download "$MODEL" --local-dir "$MODEL_DIR"
  aws s3 sync "$MODEL_DIR" "$S3_MODEL" --exclude ".cache/*" --no-progress
fi
du -sh "$MODEL_DIR"

# Shell environment for interactive sessions (scripts/connect.sh).
cat > "$HOME/.inferlearn-env" <<EOF
export INFERLEARN_BUCKET=$BUCKET
export INFERLEARN_CACHE=$CACHE
export MODEL=$MODEL
export MODEL_DIR=$MODEL_DIR
export HF_HOME=$CACHE/hf
export PATH=$VLLM_VENV/bin:\$HOME/.local/bin:\$PATH
EOF
grep -q inferlearn-env "$HOME/.bashrc" || echo '. ~/.inferlearn-env' >> "$HOME/.bashrc"

step "Recording environment"
mkdir -p "$REPO/results/env"
ENV_FILE=$REPO/results/env/$(date -u +%Y%m%dT%H%M%SZ).txt
{
  echo "date: $(date -u)"
  echo "instance: $(curl -s -H "X-aws-ec2-metadata-token: $(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" http://169.254.169.254/latest/meta-data/instance-type)"
  echo "model: $MODEL"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "$VLLM_VENV/bin/python" -c 'import vllm, torch; print("vllm", vllm.__version__); print("torch", torch.__version__, "cuda", torch.version.cuda)'
} | tee "$ENV_FILE"

if [ "$SMOKE" = 1 ]; then
  step "Smoke test: start vLLM, one request, stop"
  # max-model-len 8192: at FP16 an 8B model leaves ~4 GB of the L4's 24 GB for KV cache,
  # too little for Qwen3's default 40k context. Working out why is a good first exercise.
  LOG=$CACHE/smoke-vllm.log
  "$VLLM_VENV/bin/vllm" serve "$MODEL_DIR" --served-model-name "$MODEL" \
    --max-model-len 8192 --port 8000 >"$LOG" 2>&1 &
  PID=$!
  trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
  for _ in $(seq 120); do
    curl -sf localhost:8000/health >/dev/null && break
    kill -0 $PID 2>/dev/null || { echo "vLLM exited; last lines of $LOG:"; tail -30 "$LOG"; exit 1; }
    sleep 5
  done
  curl -sf localhost:8000/health >/dev/null || { echo "vLLM not healthy after 10 min; see $LOG"; exit 1; }
  grep -E "model weights took|Loading weights took|KV cache|Maximum concurrency" "$LOG" | tail -5 || true
  curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of France is\", \"max_tokens\": 16, \"temperature\": 0}" \
    | "$VLLM_VENV/bin/python" -c 'import json,sys; r=json.load(sys.stdin); print("completion:", repr(r["choices"][0]["text"])); print("usage:", r["usage"])'
fi

step "Ready"
cat <<EOF
Model:   $MODEL  ($MODEL_DIR)
Env:     $ENV_FILE
Serve:   scripts/connect.sh, then
         vllm serve \$MODEL_DIR --served-model-name \$MODEL --max-model-len 8192
EOF
