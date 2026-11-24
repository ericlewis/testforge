# TestForge — TypeSafe-in-a-Box & Universal Hugging Face Decision Forge

**TestForge** is both:
1. A **miniature, single-operator typed-decision model company ("TypeSafe-in-a-box", runtime and releases presented as Tern)** with five visible views (**Workbench**, **Case Library**, **Research Desk**, **Release Shelf**, **Runtime & SDK**) joined by one Git-tracked + SQLite-indexed lineage from a flagged mistake to the release notes that fixed it; and
2. A **universal Hugging Face Typed Decision Model Forge** (`noul`, `choice`, `score`) supporting encoders, rerankers, embedders, and causal decoders through pluggable `Tern`, `JevTrainer`, and native HF adapters.

### Milestone Status
- **Step One (`OPEN`):** Frozen general-purpose **Tern v0** must beat **Amber 150M (`42.75/100`)** on the complete `140,178`-request public **Decision Index 0.3** (historical Tern 50:50 is `10.73/100`, gap `-32.02`).
- **Pipeline Exercised (`PASSED` — offline rehearsal):** Local repair + invoice workflow demo, lineage, prediction-first sealed evaluation, and atomic rollback verified offline.

---

## Repository Map

| Directory | Purpose |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/SPEC.md](docs/SPEC.md) · [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | Architecture spec, operating specification (Step One Amber 150M `42.75` benchmark gate, proposed routing, Behavior + Use receipts), and 5-package delivery plan & pilot release gates. |
| [knowledge/](knowledge/README.md) | 6-part engineering knowledge base grounded in verified empirical audits (Nov 2026 RLCD analysis, Sev truncation study, Small Heads v3, Finance rotations, bare DMIS vs. reranker, AnyJev geometric pooling, and repair counterfactuals). |
| [workflows/](workflows/) | Versioned workflow directories (`workflow.json` + pure deterministic `policy.py`): `repair_triage` (`v1.1.0`, proposed routing only + separately counted Cheaper Rival #1 literal-serial shortcut) and independently authored `invoice_matching` transfer workflow. |
| [box_data/](box_data/) | Git-tracked canonical JSON records (`incidents/`, `case_families/`, `experiments/`, `releases/`, `shadow_receipts/`, atomic CAS `active_release.json` pointer) backed by a rebuildable local SQLite lineage index. |
| [configs/](configs/) | Reference JSON manifests for UltraBERT-150M (bare DMIS + Cosine default + unclamped soft CE + Step One target), ModernBERT-base, Qwen3-0.6B Prefix-Tree Causal, Gate 2A data mix & admission rules, and [dgx_spark_fleet.json](configs/dgx_spark_fleet.json) (6-node DGX Spark GB10 fleet manifest). |
| [.agents/skills/](.agents/skills/dgx-spark-skills/SKILL.md) | Installed official `NVIDIA/dgx-spark-skills` agent skill for DGX Spark (`aarch64` / GB10 / unified memory) discovery, diagnostics, and workload readiness. |
| [src/testforge/](src/testforge/) | Python package (`box`, `core`, `modeling`, `training`, `data`, `schemalab`, `distill`, `calibration`, `eval`, `flywheel`, `cli`). |
| [tests/](tests/) | Full verification suite covering both pure-Python/NumPy/SQLite/HTTP box tests and PyTorch/HF invariants. |

---

## Quick Start (Zero GPU / Zero Node Build Required)

### 1. Run the Complete Verification Suite
```bash
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
# On CPU Macs without PyTorch: 36 passed, 3 torch-only tests cleanly skipped, 0 ResourceWarnings
```

### 2. Run the Section 7 Repair + Invoice-Transfer Demo in Terminal
```bash
PYTHONPATH=src python3 -m testforge.cli demo
```

### 3. Launch the 5-View Local Workbench on Your Mac
```bash
PYTHONPATH=src python3 -m testforge.cli serve --port 8765
# Open http://127.0.0.1:8765
```

### 4. Other CLI Tools
```bash
# Re-seed Git-tracked box_data/ demo artifacts & atomic CAS release pointer
PYTHONPATH=src python3 -m testforge.cli seed-demo

# Rebuild local SQLite lineage index from Git-tracked box_data/ JSON files
PYTHONPATH=src python3 -m testforge.cli index

# Run incumbent vs candidate shadow mode with stratified audit queue (disagreements + agreements + confident auto)
PYTHONPATH=src python3 -m testforge.cli shadow --workflow repair_triage

# Inspect TestForge BackboneSpec for any supported Hugging Face architecture
PYTHONPATH=src python3 -m testforge.cli inspect-model --arch ultrabert
PYTHONPATH=src python3 -m testforge.cli inspect-model --arch qwen3

# Run closed-loop SchemaLab smoke test & estimate Gate 3 CoT-SC runtime budget
PYTHONPATH=src python3 -m testforge.cli schemalab smoke-test
PYTHONPATH=src python3 -m testforge.cli distill-budget --rows 50000 --rollouts 8 --avg-tokens 192 --tok-per-sec 12000
```

### Generate a small offline workflow corpus

```bash
PYTHONPATH=src python3 -m testforge.cli schemalab generate-workflows > workflows.jsonl
```

The default produces 18 case families and 72 native `WorkflowRecord` rows. It crosses entity binding,
latest revision, corroboration, approval limits, prerequisites, and waivers with repair, accounts payable,
and facilities. Each family contains the original case, a decisive edit, an irrelevant edit, and
a missing-evidence case. A deterministic oracle reads the displayed facts to supply the main Choice label.
A second Noul question checks an attachment that stays fixed across the four cases.
The proposed policy action lives in record metadata.

Use `--families-per-cell 12` for 216 families (864 records) and `--seed` to reproduce or vary the cases.
Rows with a shared `family_id` belong in the same split. For an independent workflow transfer test,
reserve whole mechanisms or domains and use separately authored confirmation cases.

### Full GPU Install (Training / HF / Serving)
```bash
pip install -e ".[all,dev]"
pytest -v
```
