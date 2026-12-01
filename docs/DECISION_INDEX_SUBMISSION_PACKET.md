# Turnkey Decision Index Submission Packet — `ericlewis/herb-150m` (`v1.1.4` & `v1.1.5`)

> **Governance Gate:** Do **not** open external GitHub PRs, push public HF results datasets, or post Hugging Face Space discussions without explicit `@coordinator` / Founder sign-off. This packet is turnkey and copy-ready once the official `decision_index` `--edition 0.3` run artifact is generated and approved.

---

## 1. Executive Gap Audit: Why `herb-150m` Is Not on the Leaderboard Yet

The live leaderboard ([`multimodalart/jev-decision-index`](https://huggingface.co/spaces/multimodalart/jev-decision-index)) runs **Decision Index 0.4**, whose Full score is **60% private same-skill tests + 40% private new-domain tasks** run by the maintainers on submitted models. Every submission still requires a **complete public 0.3 suite run** produced by [`apolinario/decision-index`](https://github.com/apolinario/decision-index) (`140,178` scoreable requests, `scores.json` with `"complete": true`), uploaded to a public HF dataset, and registered via a GitHub PR to `apolinario/decision-index`.

`paper/BENCH_SUBMISSION.md` completed the internal release and `v1.1` HF publication, **but none of the 4 external leaderboard submission steps were executed**:

| Step | Requirement (`apolinario/decision-index` + `multimodalart/jev-decision-index`) | Status in `paper/BENCH_SUBMISSION.md` | Current Gap / Action Required |
| :--- | :--- | :---: | :--- |
| **1. Public HF Model Weights & License** | Public HF repo with pinned commit SHA, Apache-2.0 license, runnable inference code | **Done** (`v1.1` `bd190625`; superseded by `v1.1.4` `6bff1d3c`) | **Ready** — pin `v1.1.4` (`6bff1d3c61164c958b8fb79771b16278b7862b41`) or upcoming `v1.1.5` SHA |
| **2. Official Kit `--edition 0.3` Run** | Complete run via `python -m decision_index pipeline --edition 0.3` producing `results.jsonl.gz`, `benchmark-summary.json`, `index.json`, `scores.json` (`"complete": true`), `environment.json`, `status.json` | **Missing** (only internal `testforge.eval.native_di03_8gpu` receipts exist) | **Required** — maintainers re-score `results.jsonl.gz` from the official kit |
| **3. Public HF Results Dataset** | Upload run directory to `<user>/<repo>` (e.g. `ericlewis/herb-150m-decision-index-results`) with `runs/<name>/scores.json` + `results.jsonl.gz` | **Missing** | **Required** — create public HF dataset & upload run directory |
| **4. GitHub PR to `apolinario/decision-index`** | Open PR adding row to `submissions/README.md` + model details in `submissions/herb-150m/README.md` (matching PRs `#551`, `#544`, `#550`) | **Missing** | **Required** — open PR using Section 4 templates |
| **5. HF Space Scoring / Follow-Up Post** | Post on `multimodalart/jev-decision-index` discussions (matching `#103` / `#117`) linking PR + results dataset + serving command | **Missing** | **Recommended** — post Section 5 template if PR is not picked up in the next scoring batch |

---

## 2. Engine Compatibility Audit (`v1.1.4` & `v1.1.5`)

### 2.1 Verified Model Artifact (`v1.1.4` Live on HF Hub)

- **Repository:** [`ericlewis/herb-150m`](https://huggingface.co/ericlewis/herb-150m) (`private=False`, Apache-2.0)
- **Pinned `v1.1.4` / `main` Commit SHA:** `6bff1d3c61164c958b8fb79771b16278b7862b41` (tag `v1.1.4`)
- **Architecture:** `dmis-lab/UltraBERT-150M` (24L × 768H, 152.9M params) + `HybridSetAttentionHead` (`width=384`, `sab_heads=6`, FP32) + per-type `LayerScalarMix` + fitted `cal_a`/`cal_b`
- **Context & Refusal Spec:** `max_seq_len=16384` default, `max_position_window=32768` (`decision_config.json`)
- **Verified Internal DI 0.3 Receipts (`v1.1.4`):** **43.03** DI (`--orders 1`) / **43.33** DI (`--orders 2`, `m=2.0` SDPA) / **43.28** (`flex`), `0` unsupported out of `140,178` scoreable requests
- **Latency vs. Leaderboard Gate (`≤ 1,000 ms` med/mean/p80 on 1× RTX PRO 6000):** `~2.6–4.8 ms` median (`~22–75 ms` p95) on RTX PRO 6000 — **>200× faster than the 1,000 ms gate**.

### 2.2 Compatibility Findings & Critical Guardrails

`ericlewis/herb-150m` (`6bff1d3c`) **already ships** `server.py` (FastAPI exposing `POST /v1/systemone`) and `handler.py` (`EndpointHandler` wrapping `HerbForDecisions.ask_many`), which implements the exact `decision_index` `http` engine wire format (`{"model", "state", "questions"}` → `{"answers": {qid: {"type", "choice", "probabilities", ...}}}`).

However, our code audit of `handler.py`, `modeling_herb.py`, and `apolinario/decision-index/decision_index/engines/http.py` identified **two critical compliance details**:

1. **CRITICAL — Disable Truncation (`HERB_ON_OVERFLOW=error` + `HERB_MAX_SEQ_LEN=32768`):**
   - `handler.py` defaults to `HERB_ON_OVERFLOW=truncate` and `decision_config.json` defaults to `max_seq_len=16384`.
   - Decision Index rules strictly forbid truncation (*"Do not truncate, do not drop options, do not adapt the prompt per benchmark; refuse instead."*).
   - **Fix for `v1.1.4`:** Always launch `server.py` (or `HerbEngine`) with `HERB_MAX_SEQ_LEN=32768` and `HERB_ON_OVERFLOW=error`.
2. **SUBTLE — `http.py` `CAPACITY_MARKERS` Mismatch on >32K Private-Set Inputs:**
   - On overflow, `modeling_herb.py:946` raises `ValueError("Input (... tokens) exceeds max_seq_len=32768 ...")`, which `server.py` returns as HTTP `400`.
   - `decision_index/engines/http.py` only classifies HTTP `400`/`413`/`422` as `Unsupported` if the body matches `CAPACITY_MARKERS` (`"maximum context length"`, `"context window"`, `"too many tokens"`, etc.). `"exceeds max_seq_len"` is **not** in `CAPACITY_MARKERS`, so any future >32K private-set row would be retried as an `error` over `http`.
   - **Recommended Fix (Zero-Friction, Matches PR `#551` `Tally-0.8B`):** Use the in-process `herb_engine:HerbEngine` wrapper (Section 4.3 below), which calls `HerbForDecisions` directly with `max_seq_len=32768, on_overflow="error"`, maps `ValueError` → `Unsupported(str(exc))`, and gives maintainers the fastest single-process RTX PRO 6000 latency path with zero HTTP serialization overhead.
   - **`v1.1.5` 3-Donor Release Checklist:** Before tagging `v1.1.5`:
     1. Update `modeling_herb.py` overflow `ValueError` text to include `"exceeds maximum context length"` so `http` engine users also get automatic `Unsupported` classification.
     2. Commit `herb_engine.py` directly into `ericlewis/herb-150m` alongside `server.py` and `handler.py`.
     3. Re-run the `--edition 0.3` kit against the pinned `v1.1.5` commit SHA and update the SHA/scores in Section 4 & Section 5.

---

## 3. Exact Commands: Run `decision_index` `--edition 0.3` & Package Artifacts

### 3.1 Install Kit & Stage `suite-0.3/`

```bash
# 1. Clone official kit and install dependencies
git clone https://github.com/apolinario/decision-index.git
cd decision-index
pip install -e ".[transformers,rebuild]" fastapi uvicorn httpx

# 2. Build & stage suite-0.3/ once (skip if suite-0.3/ is already built on this node)
export HF_HUB_DISABLE_XET=1
python -m decision_index suite rebuild --work work
python -m decision_index suite import \
  --rows work/artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz \
  --added-rows work/artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz \
  --gsm8k-rows work/artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz
```

### 3.2 Run Full Public 0.3 Suite

**Path A (Recommended — In-Process `herb_engine:HerbEngine`, zero HTTP overhead, clean `Unsupported` mapping):**

```bash
# Place herb_engine.py (Section 4.3) in the decision-index working directory
PYTHONPATH="." python -m decision_index pipeline \
  --edition 0.3 \
  --suite-dir suite-0.3 \
  --engine herb_engine:HerbEngine \
  --option model=ericlewis/herb-150m \
  --option revision=6bff1d3c61164c958b8fb79771b16278b7862b41 \
  --option max_seq_len=32768 \
  --option orders=1 \
  --out runs/herb-150m-v1.1.4
```

**Path B (Alternative — Shipped `server.py` + `http` Engine, zero extra code needed for `v1.1.4`):**

```bash
# Terminal 1: Start shipped FastAPI server from pinned v1.1.4 snapshot
huggingface-cli download ericlewis/herb-150m \
  --revision 6bff1d3c61164c958b8fb79771b16278b7862b41 \
  --local-dir ./herb-150m-v1.1.4

HF_MODEL_DIR=./herb-150m-v1.1.4 \
HERB_DTYPE=bfloat16 \
HERB_MAX_SEQ_LEN=32768 \
HERB_ON_OVERFLOW=error \
HERB_DEFAULT_ORDERS=1 \
uvicorn server:app --app-dir ./herb-150m-v1.1.4 --host 127.0.0.1 --port 8000

# Terminal 2: Run full public 0.3 suite via http engine
python -m decision_index pipeline \
  --edition 0.3 \
  --suite-dir suite-0.3 \
  --engine http \
  --option base_url=http://127.0.0.1:8000 \
  --option model=ericlewis/herb-150m \
  --out runs/herb-150m-v1.1.4
```

### 3.3 Verify Completeness & Package for HF Dataset Upload

```bash
# Verify scores.json reports complete=true and 0 unsupported
python3 -c '
import json
s = json.load(open("runs/herb-150m-v1.1.4/scores.json"))
assert s.get("complete") is True, f"Incomplete run: {s}"
print("complete:", s["complete"], "public_index:", s.get("index"), "unsupported:", s.get("unsupported"))
'

# After @coordinator / Founder sign-off ONLY: create public results dataset and upload
hf repo create ericlewis/herb-150m-decision-index-results --repo-type dataset
hf upload ericlewis/herb-150m-decision-index-results runs/herb-150m-v1.1.4 runs/herb-150m-v1.1.4 --repo-type dataset
```

*(Ensure `runs/herb-150m-v1.1.4/` contains `results.jsonl.gz`, `benchmark-summary.json`, `index.json`, `scores.json`, `environment.json`, and `status.json`.)*

---

## 4. Copy-Ready `apolinario/decision-index` PR Packet

> Replace `<RESULTS_DATASET_COMMIT_SHA>`, `<PUBLIC_DI_SCORE>`, `<RAW_SCORE>`, `<BREADTH_SCORE>`, `<KIT_COMMIT_SHA>`, and `<HARDWARE_AND_LATENCY>` with the exact values from `runs/herb-150m-v1.1.4/scores.json` and `environment.json` after the kit run completes. (For `v1.1.5`, swap `v1.1.4` and `6bff1d3c61164c958b8fb79771b16278b7862b41` for the pinned `v1.1.5` tag and commit SHA.)

### 4.1 PR Title & Description

- **PR Title:**
  ```text
  submissions: add Herb-150M (v1.1.4), Decision Index 0.3 public run (<PUBLIC_DI_SCORE>)
  ```
- **PR Body:**
  ```markdown
  Adds **Herb-150M (`ericlewis/herb-150m` @ `6bff1d3c61164c958b8fb79771b16278b7862b41`, Apache-2.0)** to the Decision Index text leaderboard.

  - **Model:** [`ericlewis/herb-150m`](https://huggingface.co/ericlewis/herb-150m/tree/6bff1d3c61164c958b8fb79771b16278b7862b41) (`v1.1.4`, 152.9M params, `dmis-lab/UltraBERT-150M` bidirectional encoder + `HybridSetAttentionHead`, Apache-2.0)
  - **Complete 0.3 Public Run:** [`ericlewis/herb-150m-decision-index-results`](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/<RESULTS_DATASET_COMMIT_SHA>/runs/herb-150m-v1.1.4) (`complete: true`, `140,178 / 140,178` ok, `0` unsupported)
  - **Public 0.3 Score:** `<PUBLIC_DI_SCORE>` (raw `<RAW_SCORE>`, breadth `<BREADTH_SCORE>`)
  - **Declared Limits:** Text only; `32,768` max input tokens (`max_seq_len=32768`, `on_overflow="error"`, no truncation); arbitrary `choice` / `noul` / `score` options.
  - **Runnable for Private 0.4 Eval:** Both in-process (`herb_engine:HerbEngine`) and HTTP (`POST /v1/systemone` via shipped `server.py` + `handler.py`) are supported directly from the pinned HF commit.
  ```

### 4.2 `submissions/README.md` Entry

```markdown
| [Herb-150M v1.1.4](https://huggingface.co/ericlewis/herb-150m/tree/6bff1d3c61164c958b8fb79771b16278b7862b41) @ `6bff1d3c` (open weights, Apache-2.0) | 0.3 | <PUBLIC_DI_SCORE> | [scores.json](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/blob/<RESULTS_DATASET_COMMIT_SHA>/runs/herb-150m-v1.1.4/scores.json) ([complete run](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/<RESULTS_DATASET_COMMIT_SHA>/runs/herb-150m-v1.1.4)) | `herb_engine:HerbEngine` (or `http` via shipped `server.py`) @ `6bff1d3c`; kit `<KIT_COMMIT_SHA>` (0.3) | <HARDWARE_AND_LATENCY>; bf16 backbone + fp32 `HybridSetAttentionHead`, PyTorch blocked sliding-window SDPA, `orders=1`, calibrated `cal_a`/`cal_b` | Text only; 32,768 max input tokens (`on_overflow="error"`, no truncation; 140,178 / 140,178 answered, 0 unsupported) |
```

### 4.3 `submissions/herb-150m/README.md`

```markdown
# Herb-150M (`v1.1.4`)

Herb-150M ([`ericlewis/herb-150m`](https://huggingface.co/ericlewis/herb-150m/tree/6bff1d3c61164c958b8fb79771b16278b7862b41) @ `6bff1d3c`, Apache-2.0) is a 152.9M-parameter bidirectional encoder decision model built on [`dmis-lab/UltraBERT-150M`](https://huggingface.co/dmis-lab/UltraBERT-150M) with a `HybridSetAttentionHead` (`width=384`, 6 heads, FP32) and per-type `LayerScalarMix`. It scores `choice`, `noul`, and `score` questions in a single forward pass (`0` generated tokens).

## Run

### Option A: In-process engine (`herb_engine:HerbEngine`, fastest single-process path)

```bash
pip install -e ".[transformers]"
PYTHONPATH="." python -m decision_index pipeline \
  --edition 0.3 \
  --suite-dir suite-0.3 \
  --engine herb_engine:HerbEngine \
  --option model=ericlewis/herb-150m \
  --option revision=6bff1d3c61164c958b8fb79771b16278b7862b41 \
  --option max_seq_len=32768 \
  --option orders=1 \
  --out runs/herb-150m-v1.1.4
```

### Option B: Shipped `/v1/systemone` HTTP server (`server.py`)

```bash
huggingface-cli download ericlewis/herb-150m \
  --revision 6bff1d3c61164c958b8fb79771b16278b7862b41 \
  --local-dir ./herb-150m-v1.1.4
HF_MODEL_DIR=./herb-150m-v1.1.4 HERB_DTYPE=bfloat16 HERB_MAX_SEQ_LEN=32768 \
  HERB_ON_OVERFLOW=error HERB_DEFAULT_ORDERS=1 \
  uvicorn server:app --app-dir ./herb-150m-v1.1.4 --host 127.0.0.1 --port 8000
```

## Submitted run & settings

- **Results:** [`ericlewis/herb-150m-decision-index-results`](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/<RESULTS_DATASET_COMMIT_SHA>/runs/herb-150m-v1.1.4) @ `<RESULTS_DATASET_COMMIT_SHA>` — public 0.3 index `<PUBLIC_DI_SCORE>` (raw `<RAW_SCORE>`, breadth `<BREADTH_SCORE>`), `complete: true`, `140,178 / 140,178` scored requests `ok` (`0` unsupported).
- **Hardware:** <HARDWARE_AND_LATENCY>.
- **Settings:** `bfloat16` backbone, `float32` `HybridSetAttentionHead`, `orders=1`, `max_seq_len=32768`, `on_overflow="error"`, built-in `cal_a`/`cal_b` calibration from `decision_config.json`.
- **Limits:** Text only, `32,768` max input tokens, no truncation (`Unsupported` on overflow).
```

### 4.4 Reference `herb_engine.py` Adapter (for In-Process Kit Runs & `v1.1.5` HF Repo)

```python
from __future__ import annotations

import torch
from transformers import AutoModelForMultipleChoice
from decision_index.engines.base import Engine, Unsupported


class HerbEngine(Engine):
    name = "herb"
    latency = "In-process HerbForDecisions.ask_many wall time (tokenization + forward + calibrated readout)."

    def __init__(
        self,
        model: str = "ericlewis/herb-150m",
        revision: str = "6bff1d3c61164c958b8fb79771b16278b7862b41",
        device: str | None = None,
        dtype: str = "bfloat16",
        max_seq_len: int = 32768,
        orders: int = 1,
        **options,
    ):
        super().__init__(**options)
        self.model_id = model
        self.revision = revision
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.orders = int(orders)
        self.max_seq_len = int(max_seq_len)
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.model = (
            AutoModelForMultipleChoice.from_pretrained(
                model,
                revision=revision,
                trust_remote_code=True,
                dtype=torch_dtype,
                max_seq_len=self.max_seq_len,
                on_overflow="error",
            )
            .to(self.device)
            .eval()
        )
        self.provenance = {
            "kind": "in_process",
            "repo": model,
            "revision": revision,
            "device": self.device,
            "dtype": str(dtype),
            "max_seq_len": self.max_seq_len,
            "on_overflow": "error",
            "orders": self.orders,
        }

    def __call__(self, state, questions):
        qids = list(questions.keys())
        q_list = []
        for qid in qids:
            spec = dict(questions[qid])
            raw_kind = str(spec.get("kind", spec.get("type", "choice"))).strip().lower()
            norm_kind = "noul" if raw_kind == "verify" else raw_kind
            spec["type"] = norm_kind
            if norm_kind == "choice" and "criteria" in spec and "options" not in spec:
                spec["options"] = spec["criteria"]
            elif norm_kind == "score" and "criteria" in spec and "levels" not in spec:
                spec["levels"] = spec["criteria"]
            q_list.append(spec)
        try:
            results = self.model.ask_many(
                state,
                q_list,
                orders=self.orders,
                max_seq_len=self.max_seq_len,
                on_overflow="error",
            )
        except ValueError as exc:
            raise Unsupported(str(exc)) from exc
        return {"model": self.model_id, "answers": {str(q): r for q, r in zip(qids, results)}}, None
```

---

## 5. Copy-Ready Hugging Face Space Scoring Request (`multimodalart/jev-decision-index`)

> Post on [`huggingface.co/spaces/multimodalart/jev-decision-index/discussions`](https://huggingface.co/spaces/multimodalart/jev-decision-index/discussions) **after** the GitHub PR is open and approved by `@coordinator` / Founder.

- **Discussion Title:**
  ```text
  Herb-150M (v1.1.4, 152.9M encoder) submission — decision-index PR #<PR_NUMBER>
  ```
- **Discussion Body:**
  ```markdown
  Hi! Submitting **Herb-150M (`ericlewis/herb-150m` @ `6bff1d3c61164c958b8fb79771b16278b7862b41`, Apache-2.0)** — a 152.9M-parameter bidirectional encoder decision model (`UltraBERT-150M` + `HybridSetAttentionHead`, 0 generated tokens, ~3 ms median latency on RTX PRO 6000) — for Decision Index 0.4 private evaluation.

  - **GitHub submission PR:** https://github.com/apolinario/decision-index/pull/<PR_NUMBER>
  - **Model weights (public, pinned, Apache-2.0):** https://huggingface.co/ericlewis/herb-150m/tree/6bff1d3c61164c958b8fb79771b16278b7862b41
  - **Complete 0.3 public results dataset (ungated):** https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/<RESULTS_DATASET_COMMIT_SHA>/runs/herb-150m-v1.1.4 (`complete: true`, `140,178 / 140,178` ok, `0` unsupported, public 0.3 index `<PUBLIC_DI_SCORE>`)
  - **Inference for private run:** Supports both in-process `herb_engine:HerbEngine` (included in PR) and `POST /v1/systemone` via the `server.py` + `handler.py` shipped in the model repo (`HERB_MAX_SEQ_LEN=32768 HERB_ON_OVERFLOW=error`).

  Happy to help with any setup questions or test any serving script on our side!
  ```
