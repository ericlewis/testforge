"""HTTP/GraphQL clients for Cloudflare Bridge DO and Linear `actor=app` APIs."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from testforge.linear_agent.security import scrub_secrets

LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql"


class LinearAPIError(RuntimeError):
    """Raised when a Linear GraphQL request fails at HTTP or GraphQL error layer."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(scrub_secrets(message))
        self.status_code = status_code


class BridgeAPIError(RuntimeError):
    """Raised when Cloudflare Bridge DO communication fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(scrub_secrets(message))
        self.status_code = status_code


def _http_json_sync(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: Any | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, Any]]:
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json", "User-Agent": "testforge-linear-agent/0.1"}
    if body_bytes is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return int(resp.status), data if isinstance(data, dict) else {"raw": data}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            data = json.loads(raw)
        except Exception:
            data = {"error": scrub_secrets(raw)}
        return int(exc.code), data if isinstance(data, dict) else {"error": scrub_secrets(str(data))}


class BridgeClient:
    """Async wrapper over `https://linear-agents.ericlewis.ai/hub/*`."""

    def __init__(self, bridge_url: str, bridge_token: str, *, timeout: float = 20.0) -> None:
        self.bridge_url = bridge_url.rstrip("/")
        self.bridge_token = bridge_token
        self.timeout = timeout

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.bridge_token}"}

    def ws_url(self) -> str:
        if self.bridge_url.startswith("https://"):
            return "wss://" + self.bridge_url[len("https://") :] + "/hub/stream"
        if self.bridge_url.startswith("http://"):
            return "ws://" + self.bridge_url[len("http://") :] + "/hub/stream"
        raise ValueError(f"Invalid bridge_url: {self.bridge_url!r}")

    async def get_health(self) -> dict[str, Any]:
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/health",
            method="GET",
            headers=self._auth_headers(),
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"GET /hub/health failed ({status}): {data}", status_code=status)
        return data

    async def get_mode(self) -> dict[str, Any]:
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/mode",
            method="GET",
            headers=self._auth_headers(),
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"GET /hub/mode failed ({status}): {data}", status_code=status)
        return data

    async def set_mode(
        self,
        execution_mode: str,
        *,
        canary_issues: list[str] | None = None,
        canary_label: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"execution_mode": execution_mode}
        if canary_issues is not None:
            payload["canary_issues"] = canary_issues
        if canary_label is not None:
            payload["canary_label"] = canary_label
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/mode",
            method="POST",
            headers=self._auth_headers(),
            payload=payload,
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"POST /hub/mode failed ({status}): {data}", status_code=status)
        return data

    async def pull_events(self, *, app_slug: str | None = None, limit: int = 25) -> dict[str, Any]:
        query = f"?limit={int(limit)}"
        if app_slug:
            query += f"&app={urllib.parse.quote(app_slug)}"
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/pull{query}",
            method="GET",
            headers=self._auth_headers(),
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"GET /hub/pull failed ({status}): {data}", status_code=status)
        return data

    async def ack_event(self, event_id: str) -> dict[str, Any]:
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/ack",
            method="POST",
            headers=self._auth_headers(),
            payload={"event_id": event_id},
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"POST /hub/ack failed ({status}): {data}", status_code=status)
        return data

    async def nack_event(self, event_id: str, error: str) -> dict[str, Any]:
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/nack",
            method="POST",
            headers=self._auth_headers(),
            payload={"event_id": event_id, "error": scrub_secrets(error)[:500]},
            timeout=self.timeout,
        )
        if status >= 400:
            raise BridgeAPIError(f"POST /hub/nack failed ({status}): {data}", status_code=status)
        return data

    async def get_app_token(self, app_slug: str, *, force_refresh: bool = False) -> str:
        suffix = "?force=1" if force_refresh else ""
        status, data = await asyncio.to_thread(
            _http_json_sync,
            f"{self.bridge_url}/hub/token/{urllib.parse.quote(app_slug)}{suffix}",
            method="POST",
            headers=self._auth_headers(),
            payload={"force_refresh": bool(force_refresh)},
            timeout=self.timeout,
        )
        if status >= 400 or not data.get("access_token"):
            raise BridgeAPIError(
                f"POST /hub/token/{app_slug} failed ({status}): {data.get('error', data)}",
                status_code=status,
            )
        return str(data["access_token"])


class LinearGraphQLClient:
    """Linear GraphQL client supporting per-app OAuth token refresh on 401."""

    def __init__(
        self,
        *,
        endpoint: str = LINEAR_GRAPHQL_URL,
        token: str | None = None,
        bridge_client: BridgeClient | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.endpoint = endpoint
        self._static_token = token
        self.bridge_client = bridge_client
        self.timeout = timeout
        self._token_cache: dict[str, str] = {}

    async def _resolve_token(self, app_slug: str | None, *, force_refresh: bool = False) -> str:
        if self._static_token:
            return self._static_token
        if not app_slug or not self.bridge_client:
            raise LinearAPIError("No Linear token or BridgeClient configured")
        if force_refresh or app_slug not in self._token_cache:
            self._token_cache[app_slug] = await self.bridge_client.get_app_token(
                app_slug, force_refresh=force_refresh
            )
        return self._token_cache[app_slug]

    async def graphql(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        *,
        app_slug: str | None = None,
    ) -> dict[str, Any]:
        token = await self._resolve_token(app_slug, force_refresh=False)
        status, data = await asyncio.to_thread(
            _http_json_sync,
            self.endpoint,
            method="POST",
            headers={"Authorization": f"Bearer {token}"},
            payload={"query": query, "variables": variables or {}},
            timeout=self.timeout,
        )
        if status == 401 and app_slug and self.bridge_client and not self._static_token:
            token = await self._resolve_token(app_slug, force_refresh=True)
            status, data = await asyncio.to_thread(
                _http_json_sync,
                self.endpoint,
                method="POST",
                headers={"Authorization": f"Bearer {token}"},
                payload={"query": query, "variables": variables or {}},
                timeout=self.timeout,
            )
        if status >= 400:
            raise LinearAPIError(f"Linear GraphQL HTTP {status}: {data}", status_code=status)
        errors = data.get("errors")
        if errors:
            raise LinearAPIError(f"Linear GraphQL error: {errors}", status_code=status)
        return data.get("data") or {}

    async def create_agent_activity(
        self,
        *,
        app_slug: str,
        agent_session_id: str,
        content: dict[str, Any],
        ephemeral: bool | None = None,
        signal: str | None = None,
        signal_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mutation = """
        mutation AgentActivityCreate($input: AgentActivityCreateInput!) {
          agentActivityCreate(input: $input) {
            success
            agentActivity { id createdAt }
          }
        }
        """
        inp: dict[str, Any] = {
            "agentSessionId": agent_session_id,
            "content": content,
        }
        if ephemeral is not None:
            inp["ephemeral"] = bool(ephemeral)
        if signal is not None:
            inp["signal"] = signal
        if signal_metadata is not None:
            inp["signalMetadata"] = signal_metadata
        return await self.graphql(mutation, {"input": inp}, app_slug=app_slug)

    async def emit_thought(
        self, *, app_slug: str, agent_session_id: str, body: str, ephemeral: bool = False
    ) -> dict[str, Any]:
        return await self.create_agent_activity(
            app_slug=app_slug,
            agent_session_id=agent_session_id,
            content={"type": "thought", "body": scrub_secrets(body)[:4000]},
            ephemeral=ephemeral,
        )

    async def emit_action(
        self,
        *,
        app_slug: str,
        agent_session_id: str,
        action: str,
        parameter: str,
        result: str | None = None,
    ) -> dict[str, Any]:
        content: dict[str, Any] = {
            "type": "action",
            "action": str(action)[:120],
            "parameter": scrub_secrets(parameter)[:1000],
        }
        if result is not None:
            content["result"] = scrub_secrets(result)[:2000]
        return await self.create_agent_activity(
            app_slug=app_slug, agent_session_id=agent_session_id, content=content
        )

    async def emit_response(self, *, app_slug: str, agent_session_id: str, body: str) -> dict[str, Any]:
        return await self.create_agent_activity(
            app_slug=app_slug,
            agent_session_id=agent_session_id,
            content={"type": "response", "body": scrub_secrets(body)[:16000]},
        )

    async def emit_error(self, *, app_slug: str, agent_session_id: str, body: str) -> dict[str, Any]:
        return await self.create_agent_activity(
            app_slug=app_slug,
            agent_session_id=agent_session_id,
            content={"type": "error", "body": scrub_secrets(body)[:8000]},
        )

    async def emit_elicitation(
        self,
        *,
        app_slug: str,
        agent_session_id: str,
        body: str,
        options: list[dict[str, str]],
        signal: str = "select",
    ) -> dict[str, Any]:
        return await self.create_agent_activity(
            app_slug=app_slug,
            agent_session_id=agent_session_id,
            content={"type": "elicitation", "body": scrub_secrets(body)[:4000]},
            signal=signal,
            signal_metadata={"options": options},
        )

    async def create_comment(
        self,
        *,
        app_slug: str,
        issue_id: str,
        body: str,
        parent_id: str | None = None,
    ) -> dict[str, Any]:
        mutation = """
        mutation CommentCreate($input: CommentCreateInput!) {
          commentCreate(input: $input) {
            success
            comment { id url createdAt }
          }
        }
        """
        inp: dict[str, Any] = {"issueId": issue_id, "body": scrub_secrets(body)}
        if parent_id:
            inp["parentId"] = parent_id
        return await self.graphql(mutation, {"input": inp}, app_slug=app_slug)

    async def fetch_issue(self, *, app_slug: str, issue_id: str) -> dict[str, Any]:
        query = """
        query FetchIssue($id: String!) {
          issue(id: $id) {
            id
            identifier
            title
            description
            url
            team { id key name }
            state { id name type }
            delegate { id name }
            parent { id identifier title }
          }
        }
        """
        data = await self.graphql(query, {"id": issue_id}, app_slug=app_slug)
        return data.get("issue") or {}

    async def delegate_issue(
        self,
        *,
        app_slug: str,
        issue_id: str,
        delegate_id: str,
        brief: str,
        sub_issue_title: str | None = None,
        team_id: str | None = None,
    ) -> dict[str, Any]:
        """Assign Linear `delegateId` on existing issue OR create a delegated sub-issue with `parentId`."""
        if sub_issue_title:
            resolved_team_id = team_id
            if not resolved_team_id:
                parent_issue = await self.fetch_issue(app_slug=app_slug, issue_id=issue_id)
                resolved_team_id = (parent_issue.get("team") or {}).get("id")
            if not resolved_team_id:
                raise LinearAPIError(f"Could not determine teamId for parent issue {issue_id!r}")
            mutation = """
            mutation DelegateSubIssue($input: IssueCreateInput!) {
              issueCreate(input: $input) {
                success
                issue { id identifier title url delegate { id name } }
              }
            }
            """
            return await self.graphql(
                mutation,
                {
                    "input": {
                        "teamId": resolved_team_id,
                        "parentId": issue_id,
                        "title": sub_issue_title,
                        "description": scrub_secrets(brief),
                        "delegateId": delegate_id,
                    }
                },
                app_slug=app_slug,
            )

        mutation = """
        mutation DelegateIssueUpdate($id: String!, $input: IssueUpdateInput!) {
          issueUpdate(id: $id, input: $input) {
            success
            issue { id identifier title url delegate { id name } }
          }
        }
        """
        upd = await self.graphql(
            mutation, {"id": issue_id, "input": {"delegateId": delegate_id}}, app_slug=app_slug
        )
        if brief.strip():
            await self.create_comment(app_slug=app_slug, issue_id=issue_id, body=brief)
        return upd

    async def introspect_oauth_application_create(self) -> dict[str, Any]:
        """Inspect Linear GraphQL Mutation + OAuthApplicationCreateInput schema before bootstrap."""
        query = """
        query IntrospectOAuthAppCreate {
          mutationType: __type(name: "Mutation") {
            fields {
              name
              args { name type { name kind ofType { name kind } } }
            }
          }
          inputType: __type(name: "OAuthApplicationCreateInput") {
            name
            inputFields {
              name
              type { name kind ofType { name kind } }
            }
          }
        }
        """
        data = await self.graphql(query)
        fields = ((data.get("mutationType") or {}).get("fields")) or []
        has_mutation = any(f.get("name") == "oauthApplicationCreate" for f in fields)
        input_fields = [
            f.get("name") for f in (((data.get("inputType") or {}).get("inputFields")) or [])
        ]
        return {"supported": bool(has_mutation and input_fields), "input_fields": input_fields}

    async def create_oauth_application(self, input_payload: dict[str, Any]) -> dict[str, Any]:
        mutation = """
        mutation CreateOAuthApp($input: OAuthApplicationCreateInput!) {
          oauthApplicationCreate(input: $input) {
            success
            oauthApplication {
              id
              clientId
              clientSecret
              webhookSecret
              name
            }
          }
        }
        """
        return await self.graphql(mutation, {"input": input_payload})
