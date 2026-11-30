"""Zero-dependency stdlib client for Herb HF Dedicated Inference Endpoints."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence


class HerbEndpointClient:
    """Thin client supporting keyed `predict(state, questions_dict)` plus typed helpers."""

    def __init__(
        self,
        url: str,
        *,
        timeout_s: int = 300,
        api_token: str | None = None,
        scale_up_timeout_s: int = 300,
    ) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = int(timeout_s)
        self.api_token = api_token
        self.scale_up_timeout_s = int(scale_up_timeout_s)

    def _request(
        self,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Any:
        target = f"{self.url}{path}" if path.startswith("/") else f"{self.url}/{path}"
        headers = {
            "X-Scale-Up-Timeout": str(self.scale_up_timeout_s),
            "User-Agent": "herb-endpoint-client",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        if extra_headers:
            headers.update(extra_headers)
        data: bytes | None = None
        method = "GET"
        if payload is not None:
            method = "POST"
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(target, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {err.code} from {target}: {detail}") from err

    def health(self) -> dict[str, Any]:
        return self._request("/health")

    def models(self) -> dict[str, Any]:
        return self._request("/v1/models")

    def systemone(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        model: str = "herb-latest",
        assets: Mapping[str, Any] | None = None,
        long_context: bool = False,
        danger_zone_images: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluates keyed `questions` dict via strict TypeSafe `POST /v1/systemone`."""
        payload: dict[str, Any] = {"model": model, "state": state, "questions": dict(questions)}
        if assets is not None:
            payload["assets"] = dict(assets)
        extra_headers: dict[str, str] = {}
        if long_context:
            extra_headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        has_box = any(isinstance(q, Mapping) and q.get("type") == "box" for q in questions.values())
        if danger_zone_images is True or (danger_zone_images is None and (assets is not None or has_box)):
            extra_headers["TypeSafe-Danger-Zone-Images"] = "true"
        return self._request("/v1/systemone", payload, extra_headers=extra_headers or None)

    def predict(
        self,
        state: Any,
        questions: Mapping[str, Any],
        **params: Any,
    ) -> dict[str, Any]:
        """Evaluates keyed `questions` dict over one shared `state`, returning `{\"model\": ..., \"answers\": {qid: ...}, \"usage\": ...}`."""
        payload: dict[str, Any] = {"state": state, "questions": dict(questions), **params}
        return self._request("/v1/predict", payload)

    def choose(
        self,
        state: Any,
        question: Any,
        options: Sequence[Any] | Mapping[Any, Any],
        *,
        orders: int = 1,
        **params: Any,
    ) -> dict[str, Any]:
        return self._request(
            "/",
            {"state": state, "question": question, "options": options, "kind": "choice", "orders": orders, **params},
        )

    def verify(self, state: Any, question: Any, **params: Any) -> dict[str, Any]:
        return self._request("/", {"state": state, "question": question, "kind": "noul", **params})

    def score(
        self,
        state: Any,
        question: Any,
        levels: Sequence[Any] | Mapping[Any, Any],
        **params: Any,
    ) -> dict[str, Any]:
        return self._request("/", {"state": state, "question": question, "levels": levels, "kind": "score", **params})

    def decide_batch(self, requests: Sequence[Mapping[str, Any]], **params: Any) -> list[dict[str, Any]]:
        return self._request("/", {"requests": [dict(r) for r in requests], **params})
