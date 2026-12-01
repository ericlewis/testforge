"""Tests for canonical /v1/systemone Workbench presets and GET /api/herb/presets."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from testforge.box.engines import HERB_SYSTEMONE_URL
from testforge.box.presets import build_herb_presets
from testforge.box.workbench import WorkbenchApp, create_workbench_server


def test_build_herb_presets_contains_all_canonical_presets_and_snippets() -> None:
    bundle = build_herb_presets()
    assert bundle["endpoint"] == HERB_SYSTEMONE_URL
    ids = {p["id"] for p in bundle["presets"]}
    assert {"support-triage", "jev-dropin-nested", "omni-vision-box", "invoice-matching", "driving-maneuver", "span-pii-ner", "router-10-signals", "guardrail-tool-defense"} <= ids

    by_id = {p["id"]: p for p in bundle["presets"]}
    # Verify span-pii-ner preset
    span_p = by_id["span-pii-ner"]
    assert span_p["payload"]["questions"]["sensitive_pii"]["type"] == "span"
    assert span_p["payload"]["questions"]["sensitive_pii"]["mode"] == "pii"
    assert span_p["payload"]["questions"]["entities"]["mode"] == "ner"

    # Verify router-10-signals preset
    router_p = by_id["router-10-signals"]
    assert router_p["payload"]["adapter"] == "router"
    assert {"hazard", "jailbreak", "tool_need", "domain"} <= set(router_p["payload"]["questions"].keys())

    # Verify guardrail-tool-defense preset
    gt_p = by_id["guardrail-tool-defense"]
    assert gt_p["payload"]["adapter"] == "guardrail_tool"
    assert {"prompt_injection", "action_mode"} <= set(gt_p["payload"]["questions"].keys())
    # Verify jev-latest drop-in nested criteria preset
    jev = by_id["jev-dropin-nested"]
    assert jev["model"] == "jev-latest"
    assert isinstance(jev["payload"]["questions"]["sky_color"]["criteria"]["blue"], dict)

    # Verify omni vision+box preset includes Danger-Zone-Images header
    omni = by_id["omni-vision-box"]
    assert omni["headers"]["TypeSafe-Danger-Zone-Images"] == "true"
    assert omni["payload"]["questions"]["target_box"]["type"] == "box"

    # Verify every preset generates valid curl, Python, and JavaScript snippets targeting canonical URL
    for preset in bundle["presets"]:
        for lang in ("curl", "python", "javascript"):
            snippet = preset["snippets"][lang]
            assert HERB_SYSTEMONE_URL in snippet
            assert preset["model"] in snippet
            assert "X-Herb-Model" in snippet
        # Ensure Python snippet compiles cleanly
        compile(preset["snippets"]["python"], f"<preset:{preset['id']}>", "exec")


def test_workbench_get_api_herb_presets_endpoint(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    app = WorkbenchApp(repo_root / "workflows", tmp_path / "box")
    server = create_workbench_server(app, host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"{base_url}/api/herb/presets", timeout=5.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["endpoint"] == HERB_SYSTEMONE_URL
        assert data["count"] == len(data["presets"]) >= 5
    finally:
        server.shutdown()
        server.server_close()
