# Official Decision Index 0.3 Bench & Paper Submission Packet — `Herb-150M`

## 1. Hugging Face Model Artifact (Locked)

- **Repository:** `ericlewis/herb-150m` (`https://huggingface.co/ericlewis/herb-150m`)
- **Current Visibility:** `public` (`private=False`, tag `v1.1`, Apache-2.0 `LICENSE`)
- **Promoted `main` Checkpoint:** `z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a` (`Herb-150M` Quad-DSBM, split-12 across 5 Gen-2/Gen-3 basins)
- **Pinned `main` Commit SHA (`v1.1`):** `bd190625ad2942560b0dd9cd53b95d49340f5aad` *(code+weights commit `583c5db21719c46c3e659f0519ab06ff803aa990`; identical backbone & head weights to `9d0e4262b61b1061b8b35796058f742bddd310ad`, upgraded `v1.1` thread-safe `modeling_herb.py`, `O(L·w)` sliding-window SDPA, batched `orders=4`/`ask_many`/`decide_batch`, fitted `cal_a`/`cal_b`, and Apache-2.0 `LICENSE`)*
- **Version-Pinned Branch:** `z54c-dsbm-quad-s12-hi30-20c-15b-20d-15a` (`bd190625ad2942560b0dd9cd53b95d49340f5aad`)
- **Quantized Companions (`v1.0`, public):**
  - `ericlewis/herb-150m-fp8` (`https://huggingface.co/ericlewis/herb-150m-fp8`, `5671bb0cba7db61be5951df11a1b78c81a6d47d6` / code+weights `54f61e8c962b76e5b390beaf6c5aad349071c20f`, `180.65 MiB` `float8_e4m3fn` encoder)
  - `ericlewis/herb-150m-int8` (`https://huggingface.co/ericlewis/herb-150m-int8`, `41074c1aeaee62e77163bb02e34a63bee3b48a3c` / code+weights `ad5ee848516979e918990047001b7ee536daef70`, `180.65 MiB` `int8` encoder)
- **Bundle Footprint:** `586.72 MiB` (BF16/FP32 base) · `187.73 MiB` weights total (FP8 / INT8 + FP32 head)

### Key File SHA-256 Digests

| File | SHA-256 |
| :--- | :--- |
| `model.safetensors` | `bfb0c407eb8b2479b519cf9dafdb7efd94e1df60af5ea870d12bfea0662fa308` |
| `joint_head.safetensors` | `4b2417505b3e7af50dce858d2417ed4789b648844d29607a88418ce6a4843fdc` |
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `modeling_herb.py` | `a972ed8ef74ef37de0c29e3559606e5557b6ed6a1f984873d0692550dc07a36d` |
| `hybrid_sab_head.py` | `d8fb8102feece2761c58cec4d4e737cc2185c0ea53d618bb8b7ca65d11a718cf` |
| `decision_config.json` | `89a34e374575c985be997c471fd02d64113038b61f64ef3a480b8f3c5aa2d497` |
| `config.json` | `8d7a15030bc3b72b26520a11f2a6d776f91c62cbde3baf57358045d8985c1d6e` |
| `tokenizer.json` | `38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08` |

---

## 2. Verified Complete Official Decision Index 0.3 Receipts

Suite scope: `140,620` total requests (`442` suite-excluded; `140,178` scoreable requests, `140,178 ok / 0 unsupported` across 43 datasets: 37 official index benchmarks + 6 diagnostic datasets; Clef-parity `lean_start` rendering without truncation shortcuts). Prior 150M reference SOTA: **Amber 150M (`42.75`)**.

| Checkpoint | Mode | DI | Raw | Breadth | Know. | Lang. | Retr. | Tools | Arts | Med / p95 (ms) | Delta vs. Amber 150M |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Quad-DSBM` (`main`)** | `--orders 1` | **43.01** | **57.25** | 38.60 | 14.17 | **45.58** | **65.60** | 61.92 | 31.15 | 3.1 / 28.2 | **`+0.26`** |
| **`Quad-DSBM` (`main`, TTA)** | `--orders 4` | **43.14** | 57.35 | 38.81 | 14.61 | 45.50 | **65.79** | 62.15 | 30.71 | **4.5 / 74.6** | **`+0.39`** |
| `Tri-DSBM` (`z54b_s14`) | `--orders 1` | 43.00 | **57.25** | 38.56 | 14.07 | 45.50 | 65.57 | 62.10 | **31.19** | **2.3 / 21.8** | `+0.25` |
| `Tri-DSBM` (`z54b_s14`, TTA) | `--orders 4` | 43.12 | 57.34 | 38.75 | 14.50 | 45.42 | 65.69 | **62.37** | 30.72 | 5.1 / 84.1 | `+0.37` |
| `W53c-LW` (`s12`) | `--orders 1` | 42.99 | 57.24 | 38.58 | 14.16 | 45.56 | 65.58 | 61.89 | 31.09 | **2.3 / 21.8** | `+0.24` |
| `W53c-LW` (`s12`, TTA) | `--orders 4` | **43.14** | **57.36** | **38.83** | **14.70** | 45.44 | 65.77 | 62.13 | 30.68 | 4.6 / 74.7 | **`+0.39`** |
| `W51b` (`Allow380+o4`) | `--orders 1` | 42.87 | 57.15 | 38.51 | 14.23 | 45.28 | 65.51 | 61.59 | 31.12 | 3.1 / 28.1 | `+0.12` |
| `W51b` (`Allow380+o4`, TTA) | `--orders 4` | 43.07 | 57.34 | 38.75 | 14.60 | 45.34 | 65.54 | 62.32 | 30.60 | 6.1 / 78.1 | `+0.32` |

### Quantized & Same-Card Max-Q Verification (`8× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation`, `140,620` reqs)

| Variant | Mode | DI | Raw | Breadth | Know. | Lang. | Retr. | Tools | Arts | Med / p95 (ms) | Delta vs. BF16 / Amber |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Herb-150M v1.1` (`BF16`) | `--orders 1` | **43.01** | **57.25** | 38.60 | 14.17 | **45.58** | 65.60 | **61.92** | **31.15** | 2.6 / 22.4 | `—` / `+0.26` |
| `Herb-150M v1.1` (`BF16`, TTA) | `--orders 4` | **43.13** | **57.34** | **38.79** | **14.58** | 45.50 | 65.79 | **62.15** | 30.68 | 4.8 / 74.9 | `—` / `+0.38` |
| `Herb-150M-FP8` (`w8a16`) | `--orders 1` | 42.78 | 57.07 | 38.44 | 14.30 | 45.12 | 65.75 | 61.20 | 30.71 | **2.6 / 22.1** | `-0.23` / `+0.03` |
| `Herb-150M-FP8` (`w8a16`, TTA) | `--orders 4` | **42.97** | 57.22 | 38.61 | 14.40 | 45.32 | **65.83** | 61.77 | 30.59 | 4.8 / 75.2 | `-0.16` / **`+0.22`** |
| `Herb-150M-INT8` (`w8a16`) | `--orders 1` | **42.82** | 57.07 | 38.44 | 14.11 | 45.38 | 65.66 | 61.20 | 31.08 | 2.6 / 22.4 | `-0.19` / `+0.07` |
| `Herb-150M-INT8` (`w8a16`, TTA) | `--orders 4` | 42.96 | 57.18 | **38.64** | **14.54** | 45.26 | 65.76 | 61.72 | 30.56 | 4.8 / 75.3 | `-0.17` / **`+0.21`** |
| `Herb-150M-FP8` (`w8a8` `_scaled_mm`) | `--orders 1` | 42.66 | 57.02 | 38.28 | 14.12 | 45.21 | 65.58 | 61.12 | 30.20 | 4.1 / 38.3 | `-0.35` / `-0.09` |

- **Same-Card `1× RTX PRO 6000 Max-Q` (`B=1`):** `v1.0` `32,000t` = `940.23 ms / 11,132.4 MiB` vs **`v1.1` BF16** `203.65 ms / 1,549.7 MiB` (`4.62×` faster, `7.18×` less VRAM), **`FP8 w8a16`** `205.36 ms / 1,442.3 MiB` (`219.7 MiB` idle), **`INT8 w8a16`** `205.71 ms / 1,442.3 MiB` (`219.7 MiB` idle).
- **Quantized & Max-Q Receipts:** `/Users/ericlewis/.gemini/antigravity/brain/bc6eb8c9-b81a-462b-9691-d64dca3e5623/scratch/herb_v1_1_release/results/{rtx6000_maxq_latency_vram.json,di03_quant/}`

### Verified Local Receipt Paths (`runs/`)

- `Quad-DSBM (--orders 1)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a/scores.json`
- `Quad-DSBM (--orders 4)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z54c_dsbm_quad_s12_hi30_20c_15b_20d_15a_orders4/scores.json`
- `Tri-DSBM (--orders 1)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s14_hi35_30c_35b_h25_35c_40b/scores.json`
- `Tri-DSBM (--orders 4)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z54b_dsbm_tri_s14_hi35_30c_35b_h25_35c_40b_orders4/scores.json`
- `W53c-LW (--orders 1)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z53c_lw_lo12start_hi12_50_50_h40_60/scores.json`
- `W53c-LW (--orders 4)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/z53c_lw_lo12start_hi12_50_50_h40_60_orders4/scores.json`
- `W51b (--orders 1)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/v51b_z38c_tr_o4_440k_800s_best_ema/scores.json`
- `W51b (--orders 4)`: `/Users/ericlewis/Developer/testforge/runs/rtx6000_v54_dsbm_20261126/full_di03/v51b_z38c_tr_o4_440k_800s_best_ema_orders4/scores.json`

---

## 3. Reproducible Evaluation & Loading Commands

```bash
# Single-pass Official Decision Index 0.3 evaluation (43.01 DI, 3.1 ms median)
python -m testforge.eval.native_di03_8gpu \
  --mode full --model-dir ericlewis/herb-150m \
  --suite-dir /path/to/suite_03 --gpus 8 --orders 1

# 4-way option-order averaging evaluation (43.14 DI, 4.5 ms median)
python -m testforge.eval.native_di03_8gpu \
  --mode full --model-dir ericlewis/herb-150m \
  --suite-dir /path/to/suite_03 --gpus 8 --orders 4
```

```python
import torch
from transformers import AutoModelForMultipleChoice

model = AutoModelForMultipleChoice.from_pretrained(
    "ericlewis/herb-150m",
    revision="583c5db21719c46c3e659f0519ab06ff803aa990",
    trust_remote_code=True,
    dtype=torch.bfloat16,
).to("cuda" if torch.cuda.is_available() else "cpu").eval()
```

---

## 4. Paper & Source Deliverables

- **Compiled PDF (19 pages, `407,582` bytes):** `/Users/ericlewis/Developer/testforge/paper/main.pdf`
- **Clean Self-Contained arXiv Source Tarball (`110K`, compiled & verified):** `/Users/ericlewis/Developer/testforge/paper/herb150m_arxiv.tar.gz`
- **Deterministic Table/Figure Asset Generator:** `/Users/ericlewis/Developer/testforge/paper/build_assets.py`

---

## 5. Final External Submission Checklist

1. **[x] Visibility Flipped to Public:** `ericlewis/herb-150m` (`v1.1`), `ericlewis/herb-150m-fp8`, and `ericlewis/herb-150m-int8` are live and public (`private=False`).
2. **Submit to Decision Index 0.3 Leaderboard:** Reference `ericlewis/herb-150m` at pinned commit `bd190625ad2942560b0dd9cd53b95d49340f5aad` (`43.01 --orders 1`, `43.13–43.14 --orders 4`).
3. **Upload Paper to arXiv:** Upload `/Users/ericlewis/Developer/testforge/paper/herb150m_arxiv.tar.gz` and preview `/Users/ericlewis/Developer/testforge/paper/main.pdf`.
