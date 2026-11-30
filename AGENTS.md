# TestForge Workspace & Fleet Agent Guide

## 1. Ops HQ & Cross-Thread Coordination
- **TestForge Fleet & Ops HQ** (`1b5e4bcb`) is the central coordination thread for infrastructure, Vast.ai launches/teardowns, DGX Spark scheduling, shared bucket mounts, and cross-thread blockers.
- Coordinate node claims and handoffs on the shared Ops Board (`~/bucket/ops/BOARD.md`, backed by `ericlewis/tern-decisions-master-v20-bucket/ops/`):
  - Check status before launching jobs: `.venv/bin/python scripts/ops_board.py status`
  - Claim a node: `.venv/bin/python scripts/ops_board.py claim <node> --owner <role> --note "<workload>"`
  - Post an update or handoff: `.venv/bin/python scripts/ops_board.py post --from <role> --to all --msg "<update>"`
  - Release when finished: `.venv/bin/python scripts/ops_board.py release <node>`

## 2. Fleet Topology & Safety Rails
- **Control Hub (`testforge-hub`):** GCP `us-east4-b` (`e2-standard-2`, `200 GB` disk, Tailscale `100.70.127.107`). Keep heavy training off this CPU box, and do not relay multi-100 GB datasets/checkpoints through it (Cloud NAT egress is \$0.045/GiB).
- **Vast.ai GPU Fleet:** Managed via `.venv/bin/python scripts/vast_fleet.py` (`status`, `offers`, `launch`, `destroy`, `ssh-check`). Always dry-run `launch` / `destroy` first unless explicitly executing, respect spend guardrails, and never kill or preempt active runs owned by other threads.
- **DGX Sparks (`aarch64` NVIDIA GB10, `configs/dgx_spark_fleet.json`):** Reachable from `testforge-hub` over Tailscale SSH: `banana`, `bliss`, `blossom`, `breeze`, `bubbles`, `bunny`, `buttercup` (+ Mac `fat-karen`). Run preflight (`nvidia-smi`, `free -h`, `df -h ~`, `cat ~/spark-hold.json`) before launching workloads.
- **STRICT HANDS-OFF:**
  - **NEVER** SSH to, inspect, claim, or modify **`bolt` / `bolt-1` / `codex-bolt`** (reserved teammate node). `ops_board.py` enforces this in code.
  - **NEVER** stop or modify external production H100 runs (`kfih4amf4z50hf`) without explicit human sign-off.

## 3. Shared Storage (`ericlewis/tern-decisions-master-v20-bucket`)
- `~/bucket` is persistently mounted read-write on `testforge-hub` (`hf-mount-fuse`) and all 7 non-reserved DGX Sparks (`hf-mount-nfs`). `HF_BUCKET`, `HF_BUCKET_URI`, and `HF_XET_HIGH_PERFORMANCE=1` are pre-exported fleet-wide.
- On Vast.ai GPUs, sync artifacts into `/dev/shm` with `hf buckets sync` for hot training loops, and push checkpoints directly **Vast ↔ HF Bucket**.
- **Never store live SQLite WAL DBs, `.git/`, or `.venv/` inside `~/bucket`** — keep them on local `ext4` disk.

## 4. Parallel-Thread Git & Test Hygiene
- Multiple Antigravity threads share `/home/ericlewis777_gmail_com/testforge`.
- Always check `git status --short`, stage ONLY explicit file paths (`git add <file1> <file2>`), never use `git add -A` or `git add .`, and never revert or overwrite another thread's uncommitted edits.
- Run `git pull --rebase origin main` before pushing, and verify edits with `.venv/bin/python -m pytest <target_tests>`.

## 5. Secrets Hygiene
- Credentials live outside the repo in `~/.config/testforge/secrets.env`, `~/.cache/huggingface/token`, `~/.config/vastai/vast_api_key`, and `~/.ssh/id_ed25519` (`chmod 600`). Never print, log, or commit secrets or tokens.
