# TestForge Vast.ai Training Image

Custom Vast.ai PyTorch image built on top of `vastai/pytorch` so every `8× RTX PRO 6000` cluster boots with pinned training/eval packages, `karpo-decision`, `testforge`, and fast transfer utilities (`rsync`, `zstd`, `hf_transfer`) ready on day zero.

Large checkpoints, teacher weights (Karpo-31B), and parquet packs stay out of the image layers and live in `/dev/shm` at runtime.

## Build & Push

Standard `sdpa` + cu132 Blackwell build (fast cross-build from macOS/CI):

```bash
docker buildx build \
  --platform linux/amd64 \
  -f docker/Dockerfile \
  -t ericlewis/testforge-train:cu132 \
  -t ericlewis/testforge-train:latest \
  --push .
```

Optional flags:
- `--build-arg BASE_IMAGE=vastai/pytorch:2.10.0-cu128-cuda-12.8-mini-py312-2026-11-20` (match another CUDA/PyTorch tag)
- `--build-arg INSTALL_KARPO=0` (skip `karpo-decision` if you only need training/eval)
- `--build-arg INSTALL_FLASH_ATTN=1` (compiles `flash-attn==2.8.1`; recommended on a multi-core Linux/Vast host rather than QEMU emulation)

## Vast.ai Template Settings

- **Image:** `ericlewis/testforge-train:cu132` (Docker Hub or `ghcr.io/<org>/testforge-train:cu132`)
- **Launch Mode:** Interactive SSH / Jupyter (preserves Vast.ai's built-in entrypoint and supervisor)
- **On-start Script:** `/usr/local/bin/testforge-onstart.sh`
- **Recommended Environment Variables:**
  - `HF_TOKEN=<your_token>` (authenticates private HF datasets, models, and Storage Buckets; `HF_XET_HIGH_PERFORMANCE=1` is baked in)
  - `HF_DATASET_REPO=ericlewis/tern-decisions-master-v20` (optional private HF dataset repo pulled into `/dev/shm/data/master` on boot, verified via `SHA256SUMS`, and symlinked to standard `/dev/shm` paths; also supports `HF_DATASET_REVISION`, `HF_DATASET_DEST`, `HF_DATASET_SYNC_ON_START=0`)
  - `HF_MODEL_REPOS=<repo1 repo2>` (optional space-separated HF model repos downloaded into `/dev/shm/models/<name>` on boot)
  - `HF_BUCKET=hf://buckets/<owner>/tern-forge` (optional private HF Storage Bucket synced into `/dev/shm/bucket` on boot; supports `HF_BUCKET_DEST`, `HF_BUCKET_SUBPATHS`, `HF_BUCKET_SYNC_ON_START=0`)
  - `SYNC_SSH_PUBKEY=<ssh-ed25519 ...>` (optional key appended to `/root/.ssh/authorized_keys` for peer `rsync` across clusters)
  - `TESTFORGE_GIT_REPO=<https_or_ssh_url>` and optional `TESTFORGE_GIT_REF=main` (optional boot-time sync for `/workspace/testforge`)

## Private HF Storage Buckets (Fast Artifact Sync)

Create a private Xet-backed bucket once, then sync parquets, RLCD shards, and `150M` checkpoints straight from `/dev/shm`:

```bash
/venv/main/bin/hf buckets create ericlewis/tern-forge --private
/venv/main/bin/hf buckets sync /dev/shm/v20_karpo/data hf://buckets/ericlewis/tern-forge/data/v20_karpo
/venv/main/bin/hf buckets sync /dev/shm/v19_karpo/portables hf://buckets/ericlewis/tern-forge/portables/v19
```

## GitHub Actions (GHCR) + Lightweight GitOps

Because Vast.ai GPU nodes are ephemeral (don't use Kubernetes/ArgoCD), a **2-tier GitOps** setup fits best:

1. **Image GitOps ([`.github/workflows/docker-train.yml`](../.github/workflows/docker-train.yml)):**
   - Every push to `main` touching `docker/**`, `pyproject.toml`, or `src/**` (plus manual `workflow_dispatch`) builds natively on `ubuntu-latest` (`linux/amd64`) and pushes:
     - `ghcr.io/<owner>/testforge-train:cu132`
     - `ghcr.io/<owner>/testforge-train:latest`
     - `ghcr.io/<owner>/testforge-train:sha-<short>`
   - **Vast.ai GHCR pull auth:** If the GHCR package is **public**, Vast pulls it with no credentials. If **private**, create a fine-grained/classic PAT with `read:packages` and add it to Vast.ai's Docker registry credentials (`ghcr.io`).
2. **Fast Code/Wave GitOps ([`docker/onstart.sh`](./onstart.sh)):**
   - Point your Vast.ai template at `ghcr.io/<owner>/testforge-train:cu132` with `TESTFORGE_GIT_REPO` and `TESTFORGE_GIT_REF=main` set so newly booted boxes pull the latest training scripts/losses in ~1 second without waiting on an image rebuild.
