#!/usr/bin/env python3
"""Bootstrap the 4 Herbicide Linear OAuth Apps (`chief`, `science`, `ops`, `gtm`).

Defaults to `--dry-run`. Introspects Linear's `oauthApplicationCreate` schema first;
falls back to Linear OAuth App Manifest pre-populated URLs when programmatic creation is unavailable
or when `--manifest-urls` is requested. Never prints secrets or OAuth client secrets.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.linear_agent.linear_api import LinearGraphQLClient
from testforge.linear_agent.security import parse_env_file, scrub_secrets

DEFAULT_BRIDGE_URL = "https://linear-agents.ericlewis.ai"
DEFAULT_SECRETS_ENV = Path.home() / ".config" / "testforge" / "secrets.env"
DEFAULT_APPS_REGISTRY = Path.home() / ".config" / "testforge" / "linear_apps.json"
CF_ACCOUNT_ID = "35842fe7679f61fe725e0288a3cd17dd"
CF_WORKER_NAME = "herb-linear-agents"

HERB_APPS: list[dict[str, str]] = [
    {
        "slug": "chief",
        "name": "Herb Chief",
        "description": "Herbicide Chief of Staff & cross-division coordinator (`actor=app`).",
    },
    {
        "slug": "science",
        "name": "Herb Science",
        "description": "Herbicide Model Science Lead (`actor=app`) for pretraining, evals, and checkpoints.",
    },
    {
        "slug": "ops",
        "name": "Herb Ops",
        "description": "Herbicide Ops & Serving Lead (`actor=app`) for Vast, Sparks, Bucket, and inference.",
    },
    {
        "slug": "gtm",
        "name": "Herb GTM",
        "description": "Herbicide GTM & Growth Lead (`actor=app`) for launches, docs, and customers.",
    },
]

LINEAR_WEBHOOK_RESOURCES = ["AgentSessionEvent", "Comment", "Issue"]
LINEAR_SCOPES = ["read", "write", "app:assignable", "app:mentionable"]


def build_app_specs(bridge_url: str) -> list[dict[str, Any]]:
    base = bridge_url.rstrip("/")
    specs: list[dict[str, Any]] = []
    for app in HERB_APPS:
        slug = app["slug"]
        callback_url = f"{base}/oauth/callback/{slug}"
        webhook_url = f"{base}/webhook/{slug}"
        install_url = f"{base}/oauth/install/{slug}"
        manifest_params = {
            "name": app["name"],
            "developer": "Herbicide AI",
            "developerUrl": "https://herbicide.ai",
            "description": app["description"],
            "redirectUri": callback_url,
            "callbackUrl": callback_url,
            "webhookUrl": webhook_url,
            "webhookResourceTypes": ",".join(LINEAR_WEBHOOK_RESOURCES),
            "scopes": ",".join(LINEAR_SCOPES),
        }
        manifest_url = "https://linear.app/settings/api/applications/new?" + urllib.parse.urlencode(manifest_params)
        specs.append(
            {
                "slug": slug,
                "name": app["name"],
                "description": app["description"],
                "callback_url": callback_url,
                "webhook_url": webhook_url,
                "install_url": install_url,
                "manifest_url": manifest_url,
                "webhook_resources": list(LINEAR_WEBHOOK_RESOURCES),
                "scopes": list(LINEAR_SCOPES),
            }
        )
    return specs


def _cf_put_secret_sync(
    *, account_id: str, worker_name: str, api_token: str, secret_name: str, secret_value: str
) -> dict[str, Any]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/workers/scripts/{worker_name}/secrets"
    payload = json.dumps({"name": secret_name, "text": secret_value, "type": "secret_text"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="PUT",
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "User-Agent": "testforge-linear-agent/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def save_app_registry(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Persist non-secret app metadata (`client_id`, `callback_url`, `webhook_url`, `install_url`) at chmod 0600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    sanitized = {
        slug: {
            k: v
            for k, v in info.items()
            if k in ("slug", "name", "id", "client_id", "callback_url", "webhook_url", "install_url", "app_user_id")
        }
        for slug, info in entries.items()
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (json.dumps({"apps": sanitized}, indent=2) + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


async def run_bootstrap(args: argparse.Namespace) -> int:
    specs = build_app_specs(args.bridge_url)

    if args.manifest_urls:
        print(
            json.dumps(
                {
                    "mode": "manifest_urls",
                    "apps": [
                        {
                            "slug": s["slug"],
                            "name": s["name"],
                            "manifest_url": s["manifest_url"],
                            "install_url": s["install_url"],
                            "callback_url": s["callback_url"],
                            "webhook_url": s["webhook_url"],
                        }
                        for s in specs
                    ],
                },
                indent=2,
            )
        )
        return 0

    env = parse_env_file(args.secrets_env)
    for k, v in os.environ.items():
        if v:
            env[k] = v

    linear_admin_key = env.get("LINEAR_ADMIN_API_KEY", "")
    cf_token = env.get("CLOUDFLARE_API_TOKEN", "")

    if args.dry_run:
        schema_check: dict[str, Any] = {"checked": False, "reason": "LINEAR_ADMIN_API_KEY not set"}
        if linear_admin_key and not args.skip_introspect:
            client = LinearGraphQLClient(token=linear_admin_key)
            try:
                schema_check = {"checked": True, **(await client.introspect_oauth_application_create())}
            except Exception as exc:
                schema_check = {"checked": True, "supported": False, "error": scrub_secrets(str(exc))}
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "schema_check": schema_check,
                    "apps": [
                        {
                            "slug": s["slug"],
                            "name": s["name"],
                            "callback_url": s["callback_url"],
                            "webhook_url": s["webhook_url"],
                            "install_url": s["install_url"],
                            "manifest_url": s["manifest_url"],
                        }
                        for s in specs
                    ],
                },
                indent=2,
            )
        )
        return 0

    if not linear_admin_key:
        raise SystemExit("LINEAR_ADMIN_API_KEY missing; add it to secrets.env or use --manifest-urls")

    client = LinearGraphQLClient(token=linear_admin_key)
    schema = await client.introspect_oauth_application_create()
    if not schema.get("supported"):
        print(
            json.dumps(
                {
                    "created_via": "manual_manifest_fallback",
                    "reason": "Linear GraphQL oauthApplicationCreate not supported by current schema/token",
                    "apps": [
                        {
                            "slug": s["slug"],
                            "name": s["name"],
                            "manifest_url": s["manifest_url"],
                            "install_url": s["install_url"],
                        }
                        for s in specs
                    ],
                },
                indent=2,
            )
        )
        return 2

    input_fields = set(schema.get("input_fields") or [])
    registry_entries: dict[str, dict[str, Any]] = {}
    cf_app_secrets: dict[str, dict[str, str]] = {}

    for spec in specs:
        slug = spec["slug"]
        payload: dict[str, Any] = {
            "name": spec["name"],
            "developer": "Herbicide AI",
            "developerUrl": "https://herbicide.ai",
            "description": spec["description"],
        }
        if "redirectUris" in input_fields:
            payload["redirectUris"] = [spec["callback_url"]]
        elif "callbackUrl" in input_fields:
            payload["callbackUrl"] = spec["callback_url"]
        if "grantTypes" in input_fields:
            payload["grantTypes"] = ["authorization_code", "refresh_token"]
        if "webhookUrl" in input_fields:
            payload["webhookUrl"] = spec["webhook_url"]
        if "webhookResourceTypes" in input_fields:
            payload["webhookResourceTypes"] = spec["webhook_resources"]
        if "webhookEnabled" in input_fields:
            payload["webhookEnabled"] = True
        if "idempotencyKey" in input_fields:
            payload["idempotencyKey"] = f"herb-linear-agent-{slug}-v1"

        created = await client.create_oauth_application(payload)
        app_obj = (created.get("oauthApplicationCreate") or {}).get("oauthApplication") or {}
        registry_entries[slug] = {
            "slug": slug,
            "name": app_obj.get("name") or spec["name"],
            "id": app_obj.get("id") or "",
            "client_id": app_obj.get("clientId") or "",
            "callback_url": spec["callback_url"],
            "webhook_url": spec["webhook_url"],
            "install_url": spec["install_url"],
        }
        cf_app_secrets[slug] = {
            "client_id": str(app_obj.get("clientId") or ""),
            "client_secret": str(app_obj.get("clientSecret") or ""),
            "webhook_secret": str(app_obj.get("webhookSecret") or ""),
        }

    save_app_registry(args.registry, registry_entries)

    cf_updated = False
    if cf_token:
        await asyncio.to_thread(
            _cf_put_secret_sync,
            account_id=args.cf_account_id,
            worker_name=args.cf_worker_name,
            api_token=cf_token,
            secret_name="LINEAR_APP_SECRETS_JSON",
            secret_value=json.dumps(cf_app_secrets),
        )
        cf_updated = True

    print(
        json.dumps(
            {
                "created_via": "oauthApplicationCreate",
                "registry_path": str(args.registry),
                "cloudflare_secrets_updated": cf_updated,
                "apps": registry_entries,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bootstrap 4 Herb Native Linear OAuth Apps")
    p.add_argument("--bridge-url", default=DEFAULT_BRIDGE_URL)
    p.add_argument("--secrets-env", type=Path, default=DEFAULT_SECRETS_ENV)
    p.add_argument("--registry", type=Path, default=DEFAULT_APPS_REGISTRY)
    p.add_argument("--cf-account-id", default=CF_ACCOUNT_ID)
    p.add_argument("--cf-worker-name", default=CF_WORKER_NAME)
    p.add_argument("--manifest-urls", action="store_true", help="Print official Linear OAuth App Manifest URLs")
    p.add_argument("--skip-introspect", action="store_true", help="Skip GraphQL schema check during dry-run")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_true", default=True)
    mode.add_argument("--execute", dest="dry_run", action="store_false")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(run_bootstrap(args))


if __name__ == "__main__":
    raise SystemExit(main())
