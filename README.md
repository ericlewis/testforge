# TestForge — TypeSafe-in-a-Box & Universal Hugging Face Decision Forge

**TestForge** presents three separate claims (kept strictly distinct):
1. **Model Research (`Herb-150M` Step One — `PASSED`):** `Herb-150M` `v1.1.1` Quad-DSBM (`43.01` `--orders 1`, `43.14` `--orders 4`) beats **Amber 150M (`42.75`)** by `+0.26` (`o1`) / `+0.39` (`o4`) on the complete `140,178`-request Decision Index 0.3 suite. A separate 380M checkpoint (`v11_1_380m_anchor_5050_q1_o1`) scored `44.83` (`380M` milestone only, not `150M` Step One).
2. **Offline Simulated Company Rehearsal (`TypeSafe-in-a-box`):** Demonstrates case capture, intervention probes, sealed receipts, lineage, and CAS swap/rollback using the local rule-based `EntityBindingDemoEngine` (explicitly flagged `is_simulation=True`, underpowered for production risk bounds, not a deployed trained checkpoint).
3. **Future External Customer Workflow Pilot (`PENDING`):** End-to-end measurement on fresh external cases against deterministic code and a cheap baseline remains future work.

> **Herb-150M: Good judgment on a small budget.** **Herb** is named for Herbert A. Simon and bounded rationality.

### Milestone Status
- **Step One (`Herb-150M`, `PASSED`):** Frozen general-purpose **Herb-150M** (`v1.1.1` Quad-DSBM: `43.01` `--orders 1` / `43.14` `--orders 4`) beats **Amber 150M (`42.75/100`)** by `+0.26` (`o1`) / `+0.39` (`o4`) on the complete `140,178`-request public **Decision Index 0.3** (historical Tern 50:50 was `10.73/100`).
- **Offline Rehearsal (`PASSED` — local simulation):** Local repair + invoice workflow demo, lineage, prediction-first sealed evaluation, and atomic rollback verified offline with `EntityBindingDemoEngine` (`is_simulation=True`, production Behavior/Use gates enforced separately via `check_promotion_gates`).

---

## Repository Map

| Directory | Purpose |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/SPEC.md](docs/SPEC.md) · [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) · [docs/MISSION.md](docs/MISSION.md) | Architecture spec, operating specification (Step One Amber 150M `42.75` benchmark gate, proposed routing, Behavior + Use receipts), 5-package delivery plan & pilot release gates, and project mission audit. |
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
