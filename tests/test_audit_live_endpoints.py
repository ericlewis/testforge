"""Offline mocked unit tests for `deploy/hf_endpoint/audit_live_endpoints.py`."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIT_PATH = _REPO_ROOT / "deploy" / "hf_endpoint" / "audit_live_endpoints.py"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("testforge_audit_live_endpoints", str(_AUDIT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


audit = _load_audit_module()
deploy = audit._load_deploy_module()


def _make_raw_from_preset(
    name: str,
    *,
    state: str = "running",
    ready_replica: int = 1,
    min_replica: int | None = None,
    max_replica: int | None = None,
    instance_type: str | None = None,
    instance_size: str | None = None,
    image_url: str | None = None,
    extra_env: dict[str, str] | None = None,
    include_secret_fields: bool = False,
) -> dict:
    if name in deploy.DEPLOY_PRESETS:
        preset = deploy.DEPLOY_PRESETS[name]
        env = deploy._parse_kv_entries(preset.get("env"))
        repo = preset["repo"]
        rev = preset["revision"]
        img = image_url if image_url is not None else preset["image_url"]
        inst_t = instance_type if instance_type is not None else preset["instance_type"]
        inst_s = instance_size if instance_size is not None else preset["instance_size"]
        min_r = int(preset["min_replica"]) if min_replica is None else min_replica
        max_r = int(preset["max_replica"]) if max_replica is None else max_replica
    else:
        env = {}
        repo = "ericlewis/herb-omni"
        rev = "deadbeef"
        img = image_url or "ghcr.io/ericlewis/herb-serve:legacy"
        inst_t = instance_type or "nvidia-l4"
        inst_s = instance_size or "x1"
        min_r = 0 if min_replica is None else min_replica
        max_r = 1 if max_replica is None else max_replica

    if extra_env:
        env.update(extra_env)
    if include_secret_fields:
        env["HF_TOKEN"] = "hf_SuperSecretTokenValue1234567890"
        env["API_KEY"] = "sk-SecretOpenAIKeyShouldNotLeak1234"
        env["HERB_MODEL_ID"] = "herb-omni-v3 hf_InlineSecretToken987654321"

    custom_img: dict = {"url": img, "port": 8000, "healthRoute": "/health"}
    if include_secret_fields:
        custom_img["credentials"] = {"username": "ericlewis", "password": "ghp_SecretRegPassword1234567890"}

    return {
        "status": {
            "state": state,
            "readyReplica": ready_replica,
            "targetReplica": ready_replica,
            "url": f"https://fake-{name}.endpoints.huggingface.cloud",
        },
        "compute": {
            "accelerator": "gpu",
            "instanceType": inst_t,
            "instanceSize": inst_s,
            "scaling": {"minReplica": min_r, "maxReplica": max_r},
        },
        "model": {
            "repository": repo,
            "revision": rev,
            "image": {"custom": custom_img},
            "secrets": {"MASTER_KEY": "do-not-read"} if include_secret_fields else {},
            "env": env,
        },
    }


class AuditLiveEndpointsTests(unittest.TestCase):
    def test_compliant_fleet_passes_cost_cap_and_redacts_secrets(self) -> None:
        raw_map = {
            "herb-150m-rs": _make_raw_from_preset("herb-150m-rs", include_secret_fields=True),
            "herb-380m-rs": _make_raw_from_preset("herb-380m-rs", extra_env={"HERB_PREFIX_KV": "0"}),
            "herb-omni-v3-rs": _make_raw_from_preset("herb-omni-v3-rs", extra_env={"HERB_PREFIX_KV": "false"}),
            "herb-omni": _make_raw_from_preset("herb-omni", state="paused", ready_replica=0, min_replica=0),
        }

        report = audit.audit_live_endpoints(fetch_fn=lambda name, _ns: raw_map[name])
        self.assertTrue(report["ok"])
        self.assertTrue(report["read_only"])
        self.assertEqual(report["summary"]["endpoint_count"], 4)
        self.assertEqual(report["summary"]["compliant_count"], 4)
        self.assertEqual(report["summary"]["finding_count"], 0)
        self.assertEqual(report["summary"]["active_prod_replicas"], 3)
        self.assertEqual(report["summary"]["legacy_active_replicas"], 0)
        self.assertAlmostEqual(report["cost"]["total_hf_dph"], 2.40, places=4)
        self.assertTrue(report["cost"]["cost_ok"])

        # HF keeps dormant minReplica=1 when pausing an endpoint; ready=0 & paused stays compliant with warning.
        paused_dormant_map = {
            **raw_map,
            "herb-omni": _make_raw_from_preset("herb-omni", state="paused", ready_replica=0, min_replica=1),
        }
        dormant_report = audit.audit_live_endpoints(fetch_fn=lambda name, _ns: paused_dormant_map[name])
        self.assertTrue(dormant_report["ok"])
        self.assertEqual(dormant_report["summary"]["warning_count"], 1)
        self.assertEqual(dormant_report["findings"][0]["code"], "legacy_dormant_min_replica")

        dumped = json.dumps(report) + "\n" + audit.render_markdown(report)
        self.assertNotIn("hf_SuperSecretTokenValue1234567890", dumped)
        self.assertNotIn("sk-SecretOpenAIKeyShouldNotLeak1234", dumped)
        self.assertNotIn("hf_InlineSecretToken987654321", dumped)
        self.assertNotIn("ghp_SecretRegPassword1234567890", dumped)
        self.assertNotIn("do-not-read", dumped)
        self.assertNotIn("endpoints.huggingface.cloud", dumped)

    def test_detects_image_pin_seq_len_and_prefix_kv_drift(self) -> None:
        raw_map = {
            "herb-150m-rs": _make_raw_from_preset("herb-150m-rs"),
            "herb-380m-rs": _make_raw_from_preset(
                "herb-380m-rs",
                image_url="ghcr.io/ericlewis/herb-serve:latest",
                extra_env={"HERB_MAX_SEQ_LEN": "8192", "HERB_PREFIX_KV": "1"},
            ),
            "herb-omni-v3-rs": _make_raw_from_preset("herb-omni-v3-rs"),
            "herb-omni": _make_raw_from_preset("herb-omni", state="paused", ready_replica=0, min_replica=0),
        }

        report = audit.audit_live_endpoints(fetch_fn=lambda name, _ns: raw_map[name])
        self.assertFalse(report["ok"])
        codes = {f["code"] for f in report["findings"]}
        self.assertEqual(codes, {"image_pin_drift", "max_seq_len_drift", "prefix_kv_enabled_drift"})

    def test_detects_replica_legacy_and_cost_guardrail_drift(self) -> None:
        raw_map = {
            "herb-150m-rs": _make_raw_from_preset("herb-150m-rs", ready_replica=2),
            "herb-380m-rs": _make_raw_from_preset("herb-380m-rs"),
            "herb-omni-v3-rs": _make_raw_from_preset("herb-omni-v3-rs"),
            "herb-omni": _make_raw_from_preset("herb-omni", state="running", ready_replica=1, min_replica=1),
        }

        report = audit.audit_live_endpoints(fetch_fn=lambda name, _ns: raw_map[name])
        self.assertFalse(report["ok"])
        self.assertFalse(report["cost"]["cost_ok"])
        # 2*0.80 + 1*0.80 + 1*0.80 + legacy 1*0.80 = $4.00/hr > $2.40/hr
        self.assertAlmostEqual(report["cost"]["total_hf_dph"], 4.00, places=4)
        codes = {f["code"] for f in report["findings"]}
        self.assertIn("replica_bounds_drift", codes)
        self.assertIn("state_drift", codes)
        self.assertIn("legacy_replica_active_drift", codes)
        self.assertIn("cost_guardrail_exceeded", codes)

    def test_fetch_error_is_handled_and_scrubbed(self) -> None:
        raw_map = {
            "herb-150m-rs": _make_raw_from_preset("herb-150m-rs"),
            "herb-omni-v3-rs": _make_raw_from_preset("herb-omni-v3-rs"),
            "herb-omni": _make_raw_from_preset("herb-omni", state="paused", ready_replica=0, min_replica=0),
        }

        def _fetch(name: str, _ns: str) -> dict:
            if name == "herb-380m-rs":
                raise RuntimeError("API error Authorization: Bearer FakeSecretErr987654321")
            return raw_map[name]

        report = audit.audit_live_endpoints(fetch_fn=_fetch)
        self.assertFalse(report["ok"])
        self.assertIn("endpoint_fetch_error", {f["code"] for f in report["findings"]})
        self.assertNotIn("FakeSecretErr987654321", json.dumps(report))

    def test_cli_outputs_json_and_markdown_files_with_mocked_hf_hub(self) -> None:
        raw_map = {
            "herb-150m-rs": _make_raw_from_preset("herb-150m-rs"),
            "herb-380m-rs": _make_raw_from_preset("herb-380m-rs"),
            "herb-omni-v3-rs": _make_raw_from_preset("herb-omni-v3-rs"),
            "herb-omni": _make_raw_from_preset("herb-omni", state="paused", ready_replica=0, min_replica=0),
        }
        fake_hf = types.SimpleNamespace(
            get_inference_endpoint=lambda name, namespace: types.SimpleNamespace(raw=raw_map[name], status="running")
        )
        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "drift.json"
            md_out = Path(td) / "drift.md"
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                rc = audit.main(
                    [
                        "--format",
                        "both",
                        "--json-out",
                        str(json_out),
                        "--markdown-out",
                        str(md_out),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["schema_version"], "hf_endpoint_drift_audit_v1")
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("| `herb-150m-rs` | `production` | `running` |", md_text)
            self.assertIn("| `herb-omni` | `legacy_paused` | `paused` |", md_text)


if __name__ == "__main__":
    unittest.main()
