# inferlearn

Learning inference engineering by deploying, benchmarking and tuning open-weight LLMs on AWS GPUs.

## Infrastructure (`infra/`, AWS CDK, region us-east-1)

| Piece | What it does |
|---|---|
| VPC | Public subnets in us-east-1a/1b/1c/1d, no NAT Gateway, S3 gateway endpoint |
| Security group | No inbound rules. Access is through SSM Session Manager only |
| S3 bucket | Model weight cache, benchmark results, profiles (kept if the stack is deleted) |
| Launch template `inferlearn-gpu` | g6.xlarge, Deep Learning Base AMI (Ubuntu 24.04, pinned in `cdk.context.json`), 150 GiB gp3, IMDSv2 |
| Idle auto-stop (on the instance) | Stops (not terminates) after 30 min with GPU <5% and no SSM/SSH session, so a forgotten box keeps its data |
| Uptime guard (Lambda, every 15 min) | Stops any inferlearn instance running more than 8 h since its last start |
| Budget (optional) | Monthly account budget with email alerts at 50% / 80% actual and 100% forecast |

The GPU instance is **not** in the stack. It is On-Demand and short-lived: `scripts/up.sh` creates it
from the launch template, and `scripts/down.sh` copies `~/results` to S3 and terminates it at the end of
the day. Everything else on the instance (models, packages, uncommitted code) is gone after `down.sh`.

Settings live in `infra/cdk.json` (`instanceType`, `rootVolumeGiB`, `idleMinutes`, `maxUptimeHours`, `budgetUsd`).

### Deploy

```bash
cd infra
npm install
npx cdk deploy -c budgetEmail=you@example.com
```

### Daily use

Requires the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)
(`brew install --cask session-manager-plugin`).

```bash
scripts/up.sh                # create the box (g6.xlarge, falls back to g6.2xlarge)
scripts/setup.sh             # push repo, install vLLM + bench env, fetch Qwen/Qwen3-8B, smoke test (~10 min)
scripts/connect.sh           # shell as ubuntu: `vllm serve $MODEL_DIR --served-model-name $MODEL ...`
scripts/push.sh              # after editing code on the Mac: copy the repo to the box again
scripts/down.sh              # end of day: copy ~/inferlearn/results to S3, then terminate
scripts/pull-results.sh      # copy every day's results from S3 to ./results on the Mac
```

Also: `scripts/setup.sh Qwen/Qwen3-4B` for another model, `VLLM_VERSION=x.y.z` to pin vLLM, `SMOKE=0` to skip
the smoke test; `scripts/up.sh --type g6.xlarge,g5.xlarge` for other instance types; `scripts/tunnel.sh 8000`
to reach the API from the Mac; `scripts/stop.sh` to pause without deleting; `scripts/status.sh`.

**On the box:** the repo is at `~/inferlearn` (the Mac is the source of truth, `push.sh` overwrites it),
vLLM is in `~/vllm-venv` (on `PATH`), the bench client env is `~/inferlearn/.venv` (`uv run ...`), and
weights are on the local NVMe disk at `$MODEL_DIR`. Weights are cached in `s3://<bucket>/models/`, so after
the first day they come from S3, not Hugging Face. Each setup writes the vLLM/torch/driver versions to
`results/env/`. Put them in your experiment write-ups.

**Long unattended runs:** set `DISABLED=1` in `/etc/inferlearn/autostop.conf`, and tag the instance
`inferlearn:keepalive=true` if it will run longer than 8 h. Undo both afterwards.
