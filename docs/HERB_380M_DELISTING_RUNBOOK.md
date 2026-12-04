# Herb-380M Delisting & Infrastructure Teardown Runbook

> **Status:** **Code Ready / Awaiting Independent Founder Sign-Off Across 4 Gates (`2026-12-04`)**  
> **Scope:** Clean delisting of retired explicit `herb-380m` IDs (`herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m`), edge proxy cutover (`herb-auto` / `herb-hybrid` -> `herb-150m`), reversible pause + post-soak deletion of `herb-380m-rs`, and HF Hub disposition (`ericlewis/herb-380m`).  
> **Owners:** `@vp-serving`, `@vp-ops`, `@vp-docs` · **Prior Launch Doc:** [HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md)

---

## 1. Recommended Cutover Behavior & Architecture Separation

- **Recommended Cutover Mode (`HERB_380M_DELIST_MODE="410"` — Strict `410 Gone`):**
  - Explicit requests targeting retired `herb-380m` IDs (`herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m` via JSON body, multipart `request`, `X-Herb-Model`, or `?model=`) fail closed at the Cloudflare edge with **HTTP `410 Gone`** JSON + CORS explaining that `herb-380m` is delisted and suggesting `herb-150m` / `herb-hybrid` (**zero upstream calls**).
  - Uninspectable or ambiguous payloads under strict `410` mode (for example compressed `herb-auto`/`herb-hybrid`, unreadable JSON/multipart, or `>20 MiB` uninspectable streams) also fail closed at the edge with **zero upstream calls**.
  - **Clean Separation from `herb-auto` / `herb-hybrid`:** `herb-auto` and `herb-hybrid` remain active auto-router aliases and route pure-text traffic directly to `herb-150m` (`UPSTREAM_URL`), rewriting both `model` and `X-Herb-Model` to canonical `"herb-150m"`. Keeping explicit retired IDs strict `410` avoids silently serving a different model (`150M`) behind an explicit `380M` request.
  - *(Note: `HERB_380M_DELIST_MODE="alias_150m"` remains implemented in [`deploy/cf_proxy/src/worker.js`](../deploy/cf_proxy/src/worker.js) only if a temporary soft-alias transition window with `X-Herb-Deprecated: herb-380m` / `X-Herb-Model-Resolved: herb-150m` is explicitly requested.)*
- **Catalog & Rust Origin Updates:**
  - `GET /v1/models` omits `herb-380m`, `herb-380m-latest`, and `ericlewis/herb-380m`.
  - [`deploy/herb_serve_rs/src/config.rs`](../deploy/herb_serve_rs/src/config.rs) registers `herb-omni-next` / `herb-omni-v4` aliases in `ModelCatalog` for unified multimodal origins.

---

## 2. Four Independent Founder-Approval Gates

> [!IMPORTANT]
> **Strict Guardrail:** Zero live Hugging Face Endpoint pauses/deletions, zero live Cloudflare Worker deploys, and zero Hugging Face Hub repo mutations have been executed. Each gate below requires **independent Founder sign-off** before execution.

### Gate 1 — Reversible Pause / Scale-to-Zero & Rollback Verification (`herb-380m-rs`)

Pause or scale `herb-380m-rs` to zero **before** any irreversible deletion so the GPU spend stops immediately while preserving full 1-command rollback.

- **Target Endpoint:** `herb-380m-rs` (`namespace: ericlewis`, `aws/us-east-1`, `nvidia-l4 x1`, `minReplica=1`, `https://6b0f67b377a347334142cc2f.endpoints.huggingface.cloud`).
- **Immediate Savings:** **`~$0.80/hr` (`~$584/mo`)** while paused/scaled to zero.
- **Execute (Gate 1 Sign-Off):**
  ```bash
  # Pause endpoint (reversible; preserves endpoint config, container image, and URL)
  hf endpoints pause herb-380m-rs --namespace ericlewis
  ```
- **Rollback & Verification Procedure (if needed):**
  ```bash
  # Resume endpoint and verify readiness
  hf endpoints resume herb-380m-rs --namespace ericlewis
  curl -fsS https://6b0f67b377a347334142cc2f.endpoints.huggingface.cloud/health
  ```
- **Gate 1 Exit Check:** Confirm `herb-380m-rs` status is `paused` (or `scaledToZero`), GPU billing stopped, and rollback command verified.

### Gate 2 — Cloudflare Worker Edge Deploy (`deploy/cf_proxy`)

Deploy the updated `herb-proxy` Worker so `/v1/models` drops `herb-380m*`, `herb-auto` / `herb-hybrid` pure-text traffic routes cleanly to `herb-150m`, and explicit retired `herb-380m` IDs return **HTTP `410 Gone`** (recommended clean cutover).

- **Target Vars for Strict `410` Cutover (recommended):**
  - `HERB_380M_ENDPOINT_URL: ""`
  - `HERB_380M_DELIST_MODE: "410"` *(recommended clean cutover; or `"alias_150m"` only if soft-aliasing is explicitly chosen)*
  - `CACHE_VERSION: "herb-multi-d045139-33590c4-ec64f90-b016597-delist380m"`
- **Pre-Deploy Local Gate & Deploy (Gate 2 Sign-Off):**
  ```bash
  node --test deploy/cf_proxy/worker.test.mjs tests/test_leverc_staging_dryrun.mjs
  cd deploy/cf_proxy && cf deploy
  ```
- **Post-Deploy Live Verification (`https://herb.ericlewis.ai`):**
  1. `GET /v1/models` does **not** include `herb-380m`, `herb-380m-latest`, or `ericlewis/herb-380m`.
  2. `POST /v1/systemone` with `"model": "herb-hybrid"` (pure text) returns `200` and `X-Herb-Routed-Target: herb-150m`.
  3. `POST /v1/systemone` with `"model": "herb-380m"` returns **HTTP `410`** JSON + CORS (`X-Herb-Deprecated: herb-380m`) suggesting `herb-150m` / `herb-hybrid`.
- **Gate 2 Rollback:** Re-deploy prior Worker version or set `HERB_380M_DELIST_MODE="alias_150m"` (or re-bind `HERB_380M_ENDPOINT_URL` after Gate 1 resume).

### Gate 3 — Permanent Origin Deletion (`herb-380m-rs`, Post-Soak)

Execute **only after** a soak window confirms Gate 1 (paused `herb-380m-rs`) and Gate 2 (`herb-proxy` strict `410` cutover) are healthy with zero unexpected regressions.

- **Execute (Gate 3 Sign-Off):**
  ```bash
  hf endpoints delete herb-380m-rs --namespace ericlewis
  ```
- **Note:** Irreversible endpoint deletion; if `herb-380m` ever needed to be re-served later, re-provision via `.venv/bin/python deploy/hf_endpoint/deploy.py --preset herb-380m-rs --dry-run`.

### Gate 4 — Hugging Face Hub Visibility / Archival (`ericlewis/herb-380m`)

Independent Founder decision for [`https://huggingface.co/ericlewis/herb-380m`](https://huggingface.co/ericlewis/herb-380m):

| Option | Action | Trade-Off |
| :--- | :--- | :--- |
| **Option A — Set Private (Cleanest Delisting)** | Toggle `ericlewis/herb-380m` visibility to **Private** in HF Hub settings (or `HfApi().update_repo_visibility("ericlewis/herb-380m", private=True)`). | Immediately removes `herb-380m` from public HF search, downloads, and model listings while preserving weights and revision history internally. |
| **Option B — Keep Public Archived with Deprecation Card** | Keep `ericlewis/herb-380m` public read-only, prepend a `DEPRECATED / ARCHIVED` banner to its HF `README.md`, and point users to `ericlewis/herb-150m` and `herb-hybrid`. | Preserves external links and pinned revision reproducibility (`5f703cf8` / `a5985448`) while clearly communicating delisting. |

---

## 3. Verification Commands

Run these checks locally or in CI after any update to this runbook or proxy routing:

```bash
node --test deploy/cf_proxy/worker.test.mjs tests/test_leverc_staging_dryrun.mjs
.venv/bin/python scripts/verify_docs_drift.py --strict
.venv/bin/python scripts/verify_docs_orphans.py --strict
.venv/bin/python scripts/audit_stealth_opsec.py --include-default-playground
```
