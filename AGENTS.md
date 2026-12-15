# TestForge Workspace & Fleet Agent Guide

## 1. Ops HQ & Cross-Thread Coordination
- **TestForge Fleet & Ops HQ** (`1b5e4bcb`) is the central coordination thread for infrastructure, Vast.ai launches/teardowns, DGX Spark scheduling, shared bucket mounts, and cross-thread blockers.
- Coordinate node claims and handoffs on the shared Ops Board (`~/bucket/ops/BOARD.md`, backed by `ericlewis/tern-decisions-master-v20-bucket/ops/`):
  - Check status before launching jobs: `.venv/bin/python scripts/ops_board.py status`
  - Claim a node: `.venv/bin/python scripts/ops_board.py claim <node> --owner <role> --note "<workload>"`
  - Post an update or handoff: `.venv/bin/python scripts/ops_board.py post --from <role> --to all --msg "<update>"`
  - Release when finished: `.venv/bin/python scripts/ops_board.py release <node>`

## 1b. Linear Coordination (`Herbicide` / Team `HER`)
- **System-of-Record Split:**
  - **Linear (`https://linear.app/herbicide`, Team `HER`, Projects `P-HER-1..4`):** Experiment Ledger, Gate Scorecard, Release Log & FinOps Source of Truth. Pinned in Team `HER` Home: `Herbicide Executive Control Tower`, `Herbicide Issue Templates & Guardrails`, and the `P-HER-1..4` Project Specs.
  - **`ops_board.py` / `~/bucket/ops/BOARD.md`:** Sub-minute GPU claim mutex for DGX Sparks and Vast nodes. Do **NOT** mirror ephemeral hardware locks into Linear.
- **Issue Hygiene & Templates:**
  - Every new `HER-*` issue MUST follow one of the 5 standardized templates (`GPU Run / Ablation`, `Model Certification`, `Prod Rollout`, `Founder Decision (RFC)`, `GTM / Playground Release`).
  - Assign active (`In Progress` / `Todo`) agent-owned issues to `Chief` (`@ericlewis777agents`). Assign `Eric Lewis` (`@ericlewis777`) + label `Decision Needed` **only** when founder authorization is required.
- **Sync Rhythm & Verification:**
  - After major merges, certified benchmarks, or production rollouts, post a `P-HER-*` Project Status Update and update `Herbicide Executive Control Tower` / the relevant Project Spec so every thread stays aligned.
  - `linear_linear` MCP `list_custom_views` and `list_templates` are read-only; never mark Linear UI setup issues `Done` until the created views/templates are verified via `list_custom_views` / `list_templates`.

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

## 6. Rex Terminal & Live Mission Control
- **Installed Fleet:** Superlogical **Rex `1.0.1`** + `~/.agents/skills/rex/SKILL.md` (`rex __internal skill --feature-session-naming=false`) are active on `testforge-hub` (`testforge-hub-rex.tail6b82b4.ts.net`) and all 6 non-reserved DGX Sparks (`banana`, `bliss`, `blossom`, `bubbles`, `bunny`, `buttercup`).
- **Default Execution Pattern:** Use `.venv/bin/python scripts/rex_fleet.py run --session testforge --label <task> --keep-open -- <cmd>` (or the `rex` CLI directly) for long-running evals, builds, benchmarks, and Vast.ai log tails so runs stream live in Mission Control (`rex wait` / `rex capture --trim`) on Eric's iPhone/Mac.
- **Hard Rex Rails:**
  - Background agent panes default to `--focus=false` (`scripts/rex_fleet.py` enforces this by default); never hijack active window focus unprompted.
  - **NEVER** pass tokens or secrets via `--env` (`TOKEN`, `KEY`, `SECRET`, `PASS`, `AUTH`, `CREDENTIAL` — Rex persists `--env` with the terminal block, enforced in code by `scripts/rex_fleet.py`) or print secrets into pane output.
  - **NEVER** add, inspect, or touch **`bolt` / `bolt-1` / `codex-bolt`**, **`breeze`**, or Eric's live dev endpoint on **`codex-bunny:8090`**.
  - **NEVER** stop or restart running Rex servers unless Eric explicitly asks.
  - **Rollout Gate:** Fleet-wide unattended agent expansion remains **gated** on deploying a dedicated scoped worker identity + enforceable allowed-host transport policy (modeled offline in `scripts/rex_worker_policy_canary.py`), not `scripts/rex_fleet.py` wrapper checks alone.
  - Do not enable unattended fleet-wide worker keys/ACLs until that dry canary is reviewed and explicitly approved by Eric.

## 7. Loop Engineering Discipline
- **Backpressure & Single-Owner DAG:** Never launch a new GPU training stage while uncertified checkpoints/uncommitted fixes remain open; keep `data -> train -> eval -> release` as single-writer lanes in isolated worktrees.
- **Zero-GPU Pre-Flight (`scripts/preflight_loop_guard.py`):** Run dataset toxic + pure-gold protection checks (`--check-dataset`) before launching Vast/Spark training, `--check-calib` (`abs(b) == 0.0`) after fitting calibration, and `--check-di-run` before publishing.
- **Compounding Harness + Subtraction:** Every bug fix adds an automated regression guard/test; every milestone runs a pruning pass to remove superseded one-off stage scripts and stale artifacts.
- **No Self-Rewriting + Stop Triggers:** Writer loops must not rewrite their own instructions or eval rubrics without an independent cold-read check; pause immediately on `ECE > 0.050`, `toxic_after > 0`, `hf_xet` stall `> 180s`, or `Delta_DI < 0.1`.
