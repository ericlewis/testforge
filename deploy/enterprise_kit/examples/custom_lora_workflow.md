# Custom Zero-Latency LoRA Workflow (Enterprise VPC)

`herb-serve` supports two **zero-overhead (`0.00 ms` runtime adapter tax)** paths for deploying custom domain-adapted System One models in your VPC without rebuilding container images.

---

## Path A: Merged Drop-In Checkpoint (`--merge-lora-on-export`)

Train a LoRA adapter on your internal decision/invariance dataset and merge it directly into a standalone Hugging Face / Candle checkpoint directory (`hf_export/`):

```bash
.venv/bin/python scripts/train_herb_invariance_o4_distill.py \
  --model-path ./models/herb-150m \
  --pack-dir ./data/my_domain_pack \
  --ablation-arm arm1_consistency_no_teacher \
  --train-mode lora \
  --merge-lora-on-export \
  --out-dir /srv/models/herb-150m-custom
```

Mount `/srv/models/herb-150m-custom/hf_export` read-only at `/repository` in `docker-compose.yml` (`HF_MODEL_DIR=/repository`, `HF_HUB_OFFLINE=1`) and restart the container. Requests run at identical single-pass base latency (`2.32–2.51 ms` on L4) with zero adapter routing overhead.

### Offline Merge Existing `*.safetensors` Adapters (`examples/merge_task_lora.py`)

Already trained a BF16/F16/F32 TaskLoRA or PEFT adapter (`lora_A`, `lora_B`)? Fold `W_merged = W_base + (alpha / rank) * B @ A` offline using pure NumPy + `safetensors` framing (no PyTorch or GPU required) and verify numerical equivalence:

```bash
python3 examples/merge_task_lora.py \
  --base-dir ./models/herb-150m \
  --adapter ./adapters/custom_domain_lora.safetensors \
  --out-dir ./models/herb-150m-custom
```

This writes `model.safetensors`, copies config/tokenizer metadata into `./models/herb-150m-custom`, and emits `merge_receipt.json` with per-layer `max_abs_probe_diff`.

---

## Path B: Isolated Multi-Adapter Hot-Switching (`0.000000` Off-Adapter Diff)

Keep a single frozen base checkpoint in `/repository` and mount one or more BF16 `TaskLoRALinear` adapters (`~16.9 MB` each) alongside it:

1. **Directory Auto-Discovery (`/repository/adapters/`):**
   Place adapters in `/repository/adapters/`:
   - `router_lora.safetensors` (`adapter: "router"`)
   - `guardrail_tool_lora.safetensors` (`adapter: "guardrail_tool"`)
   - `span_pii.safetensors`, `span_ner.safetensors`, `span_hallucination.safetensors`, `span_evidence.safetensors` (`type: "span"`)

2. **Explicit Environment Overrides (No Image Rebuild):**
   ```env
   HERB_ROUTER_ADAPTER_PATH=/adapters/router_lora.safetensors
   HERB_GUARDRAIL_TOOL_ADAPTER_PATH=/adapters/guardrail_tool_lora.safetensors
   HERB_SPAN_ADAPTERS_DIR=/adapters/span
   HERB_LORA_PREMERGE=true
   ```

When `HERB_LORA_PREMERGE=true`, `herb-serve` isolates each adapter mathematically (`0.000000` max abs logit diff when `adapter` is omitted or switched between concurrent requests) and emits `usage: {"input_tokens": N}` only with `Server-Timing` telemetry.
