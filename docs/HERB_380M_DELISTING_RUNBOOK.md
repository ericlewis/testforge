# Herb-380M Delisting & Infrastructure Teardown Runbook

> **Status:** **Code Ready / Awaiting Founder Sign-Off for Live Production Cutover (`2026-12-04`)**  
> **Scope:** Complete zero-breakage delisting of `herb-380m` (`herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m`), edge proxy cutover to `herb-150m` (`UPSTREAM_URL`), HF Dedicated Endpoint teardown (`herb-380m-rs`), and HF Hub repo disposition (`ericlewis/herb-380m`).  
> **Owners:** `@vp-serving`, `@vp-ops`, `@vp-docs` · **Prior Launch Doc:** [HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md)

---

## 1. Summary of Repo Changes (Merged via PR)

1. **Cloudflare Edge Proxy ([`deploy/cf_proxy/src/worker.js`](../deploy/cf_proxy/src/worker.js), [`deploy/cf_proxy/cloudflare.config.ts`](../deploy/cf_proxy/cloudflare.config.ts)):**
   - **Public Catalog Delisting:** `GET /v1/models` omits `herb-380m`, `herb-380m-latest`, and `ericlewis/herb-380m` (including filtering stale upstream entries).
   - **Hybrid Pure-Text Routing:** `herb-hybrid` and `herb-auto` pure-text payloads now route directly to `herb-150m` (`UPSTREAM_URL`) rather than preferring `HERB_380M_ENDPOINT_URL`.
   - **Legacy Caller Handling (`herb-380m`, `herb-380m-latest`, `ericlewis/herb-380m`):**
     - **Default / Soft Deprecation (`HERB_380M_DELIST_MODE` unset or `"alias_150m"`):** When `HERB_380M_ENDPOINT_URL` is unset/empty, requests softly route to `herb-150m` (`UPSTREAM_URL`), rewrite forwarded `model` / `X-Herb-Model` to `"herb-150m"`, and emit response headers `X-Herb-Deprecated: herb-380m` and `X-Herb-Model-Resolved: herb-150m` (exposed in `Access-Control-Expose-Headers`).
     - **Strict Delist Mode (`HERB_380M_DELIST_MODE="410"`):** Fails closed with HTTP `410 Gone` JSON + CORS explaining `herb-380m` is delisted and suggesting `herb-150m` / `herb-hybrid` (zero upstream calls).
     - **Staging Compatibility:** If `HERB_380M_ENDPOINT_URL` is explicitly bound and `HERB_380M_DELIST_MODE != "410"`, explicit `herb-380m` requests continue routing to that staging endpoint without breaking existing test harnesses.
   - **Cache Bust:** `CACHE_VERSION` bumped to `herb-multi-d045139-33590c4-ec64f90-b016597-delist380m` and `HERB_380M_ENDPOINT_URL` cleared (`""`) in `deploy/cf_proxy/cloudflare.config.ts`.
2. **Rust Serving Origin Alias ([`deploy/herb_serve_rs/src/config.rs`](../deploy/herb_serve_rs/src/config.rs)):**
   - Registered `herb-omni-next`, `herb-omni-v4`, `herb-omni-v4-latest`, `ericlewis/herb-omni-next`, and `ericlewis/herb-omni-v4` in `ModelCatalog` accepted aliases for multimodal omni origins so `HERB_OMNI_NEXT_ENDPOINT_URL` works cleanly on strict Rust origins.

---

## 2. Live Production Actions Awaiting Founder Sign-Off

> [!IMPORTANT]
> **Strict Guardrail:** Zero live Cloudflare deploys, zero Hugging Face Endpoint pauses/deletions, and zero Hugging Face Hub mutations have been run. Execute the steps below **in order** only after explicit Founder approval.

### Action 1 — Deploy Updated `deploy/cf_proxy` Worker (`herb-proxy`)

Roll out the updated Worker first in **soft-alias mode** so existing external callers using `"model": "herb-380m"` continue getting HTTP `200` responses via `herb-150m` with deprecation headers before tearing down the `herb-380m-rs` GPU endpoint.

1. **Confirm config in `deploy/cf_proxy/cloudflare.config.ts`:**
   - `HERB_380M_ENDPOINT_URL: ""`
   - `HERB_380M_DELIST_MODE: "alias_150m"`
   - `CACHE_VERSION: "herb-multi-d045139-33590c4-ec64f90-b016597-delist380m"`
2. **Run local unit checks before deploying:**
   ```bash
   node --test deploy/cf_proxy/worker.test.mjs tests/test_leverc_staging_dryrun.mjs
   ```
3. **Deploy `herb-proxy` (Founder / `@vp-ops` execution):**
   ```bash
   cd deploy/cf_proxy && cf deploy
   ```
4. **Verify live edge behavior (`https://herb.ericlewis.ai`):**
   - `GET /v1/models` does **not** list `herb-380m`, `herb-380m-latest`, or `ericlewis/herb-380m`.
   - `POST /v1/systemone` with `"model": "herb-hybrid"` (pure text) returns `X-Herb-Routed-Target: herb-150m`.
   - `POST /v1/systemone` with `"model": "herb-380m"` returns HTTP `200`, `X-Herb-Routed-Target: herb-150m`, `X-Herb-Deprecated: herb-380m`, and `X-Herb-Model-Resolved: herb-150m`.
5. **Optional Phase 2 (`HERB_380M_DELIST_MODE="410"`):**
   - After monitoring `X-Herb-Deprecated` usage and confirming external migration, optionally flip `HERB_380M_DELIST_MODE` to `"410"` and redeploy `herb-proxy` to fail closed with HTTP `410 Gone` JSON + CORS.

### Action 2 — Pause / Delete Live HF Inference Endpoint `herb-380m-rs`

Once Action 1 is live and verified (ensuring `herb-proxy` no longer sends traffic to `https://6b0f67b377a347334142cc2f.endpoints.huggingface.cloud`):

- **Target Endpoint:** `herb-380m-rs` (`namespace: ericlewis`, `aws/us-east-1`, `nvidia-l4 x1`, `minReplica=1`).
- **Expected Cost Savings:** **`~$0.80/hr` (`~$584/mo`)** immediately upon pause or deletion.
- **Recommended Sequence:**
  1. **Pause first** (`minReplica=0` / pause via HF Inference Endpoints UI or `hf endpoints pause herb-380m-rs --namespace ericlewis`) for a brief bake window to verify zero missed callers.
  2. **Delete permanently** (`hf endpoints delete herb-380m-rs --namespace ericlewis`) after bake confirmation.

### Action 3 — Privatize or Archive HF Hub Repo `ericlewis/herb-380m` (Founder Decision)

Choose one of the following two dispositions for [`https://huggingface.co/ericlewis/herb-380m`](https://huggingface.co/ericlewis/herb-380m):

| Option | Action | Trade-Off |
| :--- | :--- | :--- |
| **Option A — Set Private (Cleanest Delisting)** | Toggle `ericlewis/herb-380m` visibility to **Private** in HF Hub settings (or `HfApi().update_repo_visibility("ericlewis/herb-380m", private=True)`). | Immediately removes `herb-380m` from public HF search, downloads, and model listings while preserving all internal weights and revision history. |
| **Option B — Keep Public Archived with Deprecation Card** | Keep `ericlewis/herb-380m` public read-only, prepend a `DEPRECATED / ARCHIVED` banner to its HF `README.md`, and link to `ericlewis/herb-150m` and `herb-hybrid`. | Preserves external links and pinned revision reproducibility (`5f703cf8` / `a5985448`) while clearly signaling deprecation to visitors. |

---

## 3. Verification Commands

Run these checks locally or in CI after any update to this runbook or proxy routing:

```bash
node --test deploy/cf_proxy/worker.test.mjs tests/test_leverc_staging_dryrun.mjs
.venv/bin/python scripts/verify_docs_drift.py --strict
.venv/bin/python scripts/verify_docs_orphans.py --strict
.venv/bin/python scripts/audit_stealth_opsec.py --include-default-playground
```
