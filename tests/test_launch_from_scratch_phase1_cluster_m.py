"""Tests for `scripts/launch_from_scratch_phase1_cluster_m_8gpu.sh`."""

from __future__ import annotations

import ast
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "launch_from_scratch_phase1_cluster_m_8gpu.sh"
TRAINER = REPO_ROOT / "scripts" / "train_from_scratch_herb_8gpu.py"

# Fallback locked CLI flag set from `train_from_scratch_herb_8gpu.py` (91de42b)
# used when running on a worktree prior to the trainer branch merging into main.
_LOCKED_TRAINER_FLAGS: frozenset[str] = frozenset(
    {
        "--tier",
        "--objective",
        "--optimizer-mode",
        "--corpus-dir",
        "--firewall-receipt",
        "--out-dir",
        "--out-json",
        "--tokenizer-dir",
        "--device",
        "--seq-len",
        "--max-seq-len",
        "--steps",
        "--micro-batch-size",
        "--micro-batch",
        "--sys1-micro-batch-size",
        "--grad-accum-steps",
        "--grad-accum",
        "--eval-every",
        "--save-every",
        "--max-val-rows",
        "--seed",
        "--muon-lr",
        "--adamw-lr",
        "--head-lr",
        "--muon-weight-decay",
        "--adamw-weight-decay",
        "--sys1-loss-weight",
        "--max-grad-norm",
        "--wsd-schedule",
        "--warmup-frac",
        "--stable-frac",
        "--min-lr-ratio",
        "--bf16",
        "--no-bf16",
        "--gradient-checkpointing",
        "--no-gradient-checkpointing",
        "--use-flash-attn",
        "--export-quantize",
        "--init-bundle",
        "--stage-label",
        "--vocab-size",
        "--offline-synthetic",
        "--dry-run",
        "--plan-only",
    }
)


def _extract_ast_cli_flags(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "add_argument":
                is_bool_opt = any(
                    kw.arg == "action"
                    and isinstance(kw.value, ast.Attribute)
                    and kw.value.attr == "BooleanOptionalAction"
                    for kw in node.keywords
                )
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                        flags.add(arg.value)
                        if is_bool_opt:
                            flags.add("--no-" + arg.value[2:])
    return flags


def _run_launcher(args: list[str], *, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )


class TestLaunchFromScratchPhase1ClusterM(unittest.TestCase):
    def test_bash_syntax_executable_and_bucket_contract(self) -> None:
        self.assertTrue(LAUNCHER.is_file())
        self.assertTrue(os.access(LAUNCHER, os.X_OK), "Launcher script must be executable (+x)")
        res = subprocess.run(["bash", "-n", str(LAUNCHER)], text=True, capture_output=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        src = LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("pretrain_shards/v1", src)
        self.assertIn("research/from_scratch_phase1_cluster_m", src)
        self.assertIn("torchrun", src)
        self.assertIn("campaign.done", src)

    def test_ast_cli_flag_parity_and_vram_profiles(self) -> None:
        supported_flags = (
            _extract_ast_cli_flags(TRAINER) | {"--init-bundle", "--stage-label"}
            if TRAINER.is_file()
            else _LOCKED_TRAINER_FLAGS
        )

        cases = [
            # (tier, force_vram_mib, expected_mb, expected_ga, expected_ckpt_flag)
            ("herb_150m", "32607", "16", "8", "--no-gradient-checkpointing"),
            ("herb_150m", "97887", "32", "4", "--no-gradient-checkpointing"),
            ("herb_380m", "32607", "8", "16", "--gradient-checkpointing"),
            ("herb_380m", "97887", "16", "8", "--no-gradient-checkpointing"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tier, vram_mib, exp_mb, exp_ga, exp_ckpt in cases:
                res = _run_launcher(
                    ["--tier", tier, "--print-cmd-only"],
                    env_overrides={
                        "WORK_ROOT": f"{td}/{tier}_{vram_mib}",
                        "FORCE_GPU_VRAM_MIB": vram_mib,
                        "FORCE_SHM_AVAIL_GB": "120",
                        "TORCHRUN_BIN": "/bin/echo",
                    },
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                cmd_line = [ln for ln in res.stdout.strip().splitlines() if "train_from_scratch_herb_8gpu.py" in ln][-1]
                tokens = shlex.split(cmd_line)
                cli_flags = [t for t in tokens if t.startswith("--") and t != "--nproc_per_node=1" and not t.startswith("--nproc_per_node")]
                # Strip torchrun's --standalone / --nproc_per_node=* before checking trainer parser parity
                trainer_idx = next(i for i, t in enumerate(tokens) if t.endswith("train_from_scratch_herb_8gpu.py"))
                trainer_tokens = tokens[trainer_idx + 1 :]
                trainer_flags = [t for t in trainer_tokens if t.startswith("--")]
                unknown = set(trainer_flags) - supported_flags
                self.assertEqual(unknown, set(), f"Unsupported trainer flags: {unknown}")

                self.assertEqual(trainer_tokens[trainer_tokens.index("--micro-batch-size") + 1], exp_mb)
                self.assertEqual(trainer_tokens[trainer_tokens.index("--grad-accum-steps") + 1], exp_ga)
                self.assertIn(exp_ckpt, trainer_tokens)
                self.assertIn("--nproc_per_node=8", cmd_line)

    def test_stage2_seq4096_vram_scaling_and_init_bundle_defaults(self) -> None:
        # Use locked 8f6fe68 flags when trainer isn't updated in local worktree yet
        supported_flags = (
            _extract_ast_cli_flags(TRAINER) | {"--init-bundle", "--stage-label"}
            if TRAINER.is_file()
            else _LOCKED_TRAINER_FLAGS
        )
        seq4096_cases = [
            ("herb_150m", "97887", "4", "4", "4", "--no-gradient-checkpointing"),
            ("herb_150m", "32607", "2", "8", "2", "--no-gradient-checkpointing"),
            ("herb_380m", "97887", "2", "8", "2", "--no-gradient-checkpointing"),
            ("herb_380m", "32607", "1", "16", "1", "--gradient-checkpointing"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for tier, vram_mib, exp_mb, exp_ga, exp_sys1_mb, exp_ckpt in seq4096_cases:
                res = _run_launcher(
                    [
                        "--tier",
                        tier,
                        "--seq-len",
                        "4096",
                        "--max-seq-len",
                        "16384",
                        "--init-bundle",
                        f"{td}/phase1_bundle",
                        "--stage-label",
                        "stage2_4k",
                        "--bucket-out-rel",
                        "research/from_scratch_stage2_cluster_m",
                        "--print-cmd-only",
                    ],
                    env_overrides={
                        "WORK_ROOT": f"{td}/s2_{tier}_{vram_mib}",
                        "FORCE_GPU_VRAM_MIB": vram_mib,
                        "FORCE_SHM_AVAIL_GB": "120",
                        "TORCHRUN_BIN": "/bin/echo",
                    },
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                cmd_line = [ln for ln in res.stdout.strip().splitlines() if "train_from_scratch_herb_8gpu.py" in ln][-1]
                tokens = shlex.split(cmd_line)
                trainer_idx = next(i for i, t in enumerate(tokens) if t.endswith("train_from_scratch_herb_8gpu.py"))
                trainer_tokens = tokens[trainer_idx + 1 :]
                trainer_flags = [t for t in trainer_tokens if t.startswith("--")]
                self.assertEqual(set(trainer_flags) - supported_flags, set())
                self.assertEqual(trainer_tokens[trainer_tokens.index("--micro-batch-size") + 1], exp_mb)
                self.assertEqual(trainer_tokens[trainer_tokens.index("--grad-accum-steps") + 1], exp_ga)
                self.assertEqual(trainer_tokens[trainer_tokens.index("--sys1-micro-batch-size") + 1], exp_sys1_mb)
                self.assertIn(exp_ckpt, trainer_tokens)
                self.assertEqual(trainer_tokens[trainer_tokens.index("--max-seq-len") + 1], "16384")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--stage-label") + 1], "stage2_4k")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--init-bundle") + 1], f"{td}/phase1_bundle")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--muon-lr") + 1], "5e-4")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--adamw-lr") + 1], "1.5e-4")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--head-lr") + 1], "3e-4")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--warmup-frac") + 1], "0.05")
                self.assertEqual(trainer_tokens[trainer_tokens.index("--stable-frac") + 1], "0.55")

    def test_shm_low_space_fallback_and_hf_token_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws_fallback = Path(td) / "workspace_fallback"
            res = _run_launcher(
                ["--print-cmd-only"],
                env_overrides={
                    "FORCE_SHM_AVAIL_GB": "12",
                    "WORKSPACE_FALLBACK_ROOT": str(ws_fallback),
                    "HF_TOKEN": "hf_test_secret_token_do_not_leak",
                    "TORCHRUN_BIN": "/bin/echo",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("falling back to /workspace/from_scratch_phase1_cluster_m", res.stdout)
            self.assertNotIn("hf_test_secret_token_do_not_leak", res.stdout)
            self.assertNotIn("hf_test_secret_token_do_not_leak", res.stderr)
            tok_out = ws_fallback / "hf_cache" / "token"
            self.assertTrue(tok_out.is_file())
            self.assertEqual(tok_out.read_text(encoding="utf-8").strip(), "hf_test_secret_token_do_not_leak")

    def test_fail_closed_firewall_receipt_gate_rejects_bad_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            corpus.mkdir(parents=True, exist_ok=True)
            (corpus / "manifest.json").write_text(json.dumps({"schema_version": "v1"}), encoding="utf-8")

            bad_receipts = [
                {"verdict": "NO-GO", "total_violations": 0, "six_gram_collisions": 0, "karpo_kd_rows": 0, "firewall_text_hash_count": 100},
                {"verdict": "GO", "total_violations": 1, "six_gram_collisions": 0, "karpo_kd_rows": 0, "firewall_text_hash_count": 100},
                {"verdict": "GO", "total_violations": 0, "six_gram_collisions": 2, "karpo_kd_rows": 0, "firewall_text_hash_count": 100},
                {"verdict": "GO", "total_violations": 0, "six_gram_collisions": 0, "karpo_kd_rows": 5, "firewall_text_hash_count": 100},
                {"verdict": "GO", "total_violations": 0, "six_gram_collisions": 0, "karpo_kd_rows": 0, "firewall_text_hash_count": 0},
            ]
            for bad in bad_receipts:
                (corpus / "eval_firewall_receipt.json").write_text(json.dumps(bad), encoding="utf-8")
                res = _run_launcher(
                    ["--plan-only", "--corpus-dir", str(corpus)],
                    env_overrides={
                        "WORK_ROOT": str(root / "work"),
                        "FORCE_SHM_AVAIL_GB": "120",
                        "TRAINER": "/bin/true",
                    },
                )
                self.assertNotEqual(res.returncode, 0, f"Bad receipt unexpectedly passed: {bad}")
                self.assertEqual((root / "work" / "campaign.done").read_text(encoding="utf-8").strip(), "FAIL")

    def test_plan_only_and_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            out_dir = root / "out"
            corpus = root / "corpus"
            corpus.mkdir(parents=True, exist_ok=True)
            (corpus / "manifest.json").write_text(json.dumps({"schema_version": "v1"}), encoding="utf-8")
            (corpus / "eval_firewall_receipt.json").write_text(
                json.dumps(
                    {
                        "verdict": "GO",
                        "total_violations": 0,
                        "six_gram_collisions": 0,
                        "karpo_kd_rows": 0,
                        "firewall_text_hash_count": 37651,
                    }
                ),
                encoding="utf-8",
            )

            if TRAINER.is_file() and _HAS_TORCH:
                res = _run_launcher(
                    ["--dry-run", "--offline-synthetic", "--tier", "herb_50m_proxy", "--steps", "2", "--out-dir", str(out_dir)],
                    env_overrides={"WORK_ROOT": str(work), "FORCE_SHM_AVAIL_GB": "120", "DEVICE": "cpu"},
                )
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                self.assertEqual((work / "campaign.done").read_text(encoding="utf-8").strip(), "OK")
                self.assertTrue((out_dir / "from_scratch_phase1_report.json").is_file())
            else:
                # Stub trainer verifying launcher -> firewall gate -> post-run integrity -> campaign.done
                stub = root / "stub_trainer.py"
                stub.write_text(
                    "import json, sys\n"
                    "from pathlib import Path\n"
                    "args = sys.argv[1:]\n"
                    "out_dir = Path(args[args.index('--out-dir') + 1])\n"
                    "out_dir.mkdir(parents=True, exist_ok=True)\n"
                    "(out_dir / 'from_scratch_phase1_report.json').write_text(json.dumps({\n"
                    "  'zero_wd_violations': 0, 'nan_inf_count': 0, 'rank_gate_shape': [],\n"
                    "  'fp8_quant_snr': {'passes_28db_gate': True}\n"
                    "}))\n",
                    encoding="utf-8",
                )
                res = _run_launcher(
                    ["--plan-only", "--corpus-dir", str(corpus), "--out-dir", str(out_dir)],
                    env_overrides={
                        "WORK_ROOT": str(work),
                        "FORCE_SHM_AVAIL_GB": "120",
                        "TRAINER": str(stub),
                    },
                )
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                self.assertEqual((work / "campaign.done").read_text(encoding="utf-8").strip(), "OK")

    def test_v2_1b_corpus_subpath_isolation_and_60_shard_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            # Pre-populate v1 manifest to prove CORPUS_SUBPATH=pretrain_shards/v2_1b isolates cleanly
            v1_dir = work / "pretrain_shards" / "v1"
            v1_dir.mkdir(parents=True, exist_ok=True)
            (v1_dir / "manifest.json").write_text(json.dumps({"schema_version": "v1"}), encoding="utf-8")

            v2_dir = work / "pretrain_shards" / "v2_1b"
            v2_dir.mkdir(parents=True, exist_ok=True)
            mlm_shards = []
            for w in range(3):
                for idx in range(15):
                    name = f"mlm_train_w{w}_{idx:04d}.parquet"
                    (v2_dir / name).write_bytes(b"PAR1")
                    mlm_shards.append({"path": name, "rows": 50000})
            dec_shards = []
            for idx in range(11):
                name = f"decision_train_{idx:04d}.parquet"
                (v2_dir / name).write_bytes(b"PAR1")
                dec_shards.append({"path": name, "rows": 20000})
            (v2_dir / "mlm_val.parquet").write_bytes(b"PAR1")
            (v2_dir / "decision_val.parquet").write_bytes(b"PAR1")
            (v2_dir / "eval_firewall_receipt.json").write_text(
                json.dumps(
                    {
                        "verdict": "GO",
                        "total_violations": 0,
                        "six_gram_collisions": 0,
                        "karpo_kd_rows": 0,
                        "firewall_text_hash_count": 37651,
                    }
                ),
                encoding="utf-8",
            )
            (v2_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "pretrain_shards_v2_1b",
                        "files": {
                            "mlm_train_shards": mlm_shards,
                            "mlm_val": {"path": "mlm_val.parquet"},
                            "decision_train_shards": dec_shards,
                            "decision_val": {"path": "decision_val.parquet"},
                            "eval_firewall_receipt": {"path": "eval_firewall_receipt.json"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            res = _run_launcher(
                ["--print-cmd-only"],
                env_overrides={
                    "WORK_ROOT": str(work),
                    "CORPUS_SUBPATH": "pretrain_shards/v2_1b",
                    "FORCE_SHM_AVAIL_GB": "120",
                    "FORCE_GPU_VRAM_MIB": "97887",
                    "TORCHRUN_BIN": "/bin/echo",
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            cmd_line = [ln for ln in res.stdout.strip().splitlines() if "train_from_scratch_herb_8gpu.py" in ln][-1]
            tokens = shlex.split(cmd_line)
            self.assertEqual(tokens[tokens.index("--corpus-dir") + 1], str(v2_dir))
            self.assertEqual(tokens[tokens.index("--firewall-receipt") + 1], str(v2_dir / "eval_firewall_receipt.json"))


if __name__ == "__main__":
    unittest.main()
