"""Zero-dependency typed Python client for the Herb System One API (/v1/systemone).

Matches `docs/openapi_systemone.yaml` and `deploy/herb_serve_rs/src/api.rs` bit-for-bit:
- All 5 primitives: `noul`, `choice`, `score`, `box`, `span`
- Top-level & per-question `adapter` (e.g. `adapter="router"`)
- Object-map multimodal `assets` (`image` / `audio`, base64 or file helper)
- `usage: {"input_tokens": int}` (zero output tokens)
- `Server-Timing` + `X-Herb-*` response header parsing

Requires only the Python 3.10+ standard library (`urllib.request`, `json`, `base64`).
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

DEFAULT_BASE_URL = "https://herb.ericlewis.ai"

ContentValue = str | dict[str, Any] | list[Any]
ImageFormat = Literal["png", "jpg", "jpeg", "webp", "gif", "bmp"]
SpanMode = Literal["ner", "pii", "evidence", "hallucination", "custom"]


# ---------------------------------------------------------------------------
# Typed Request Schemas
# ---------------------------------------------------------------------------


class ImageAsset(TypedDict, total=False):
    type: Literal["image"]
    format: ImageFormat | None
    data_base64: str
    part: str


class AudioAsset(TypedDict, total=False):
    type: Literal["audio"]
    format: str | None
    sampling_rate: int
    data_base64: str
    part: str
    array: list[float] | list[list[float]]


Asset = ImageAsset | AudioAsset


class NoulQuestion(TypedDict, total=False):
    type: Literal["noul"]
    instructions: ContentValue | None
    criteria: dict[Literal["true", "false"], ContentValue | None] | None
    adapter: str | None


class ChoiceQuestion(TypedDict, total=False):
    type: Literal["choice"]
    instructions: ContentValue | None
    criteria: dict[str, ContentValue | None]
    adapter: str | None


class ScoreQuestion(TypedDict, total=False):
    type: Literal["score"]
    instructions: ContentValue | None
    criteria: list[ContentValue]
    adapter: str | None


class BoxQuestion(TypedDict, total=False):
    type: Literal["box"]
    instructions: ContentValue | None
    adapter: str | None


class SpanQuestion(TypedDict, total=False):
    type: Literal["span"]
    mode: SpanMode | None
    target: str | None
    instructions: str
    labels: dict[str, str] | None
    threshold: float | None
    max_spans: int | None
    allow_overlap: bool | None
    adapter: str | None


Question = NoulQuestion | ChoiceQuestion | ScoreQuestion | BoxQuestion | SpanQuestion


# ---------------------------------------------------------------------------
# Typed Response Schemas
# ---------------------------------------------------------------------------


class NoulAnswer(TypedDict):
    type: Literal["noul"]
    noul: float


class ChoiceAnswer(TypedDict):
    type: Literal["choice"]
    choice: str
    confidence: float
    probabilities: dict[str, float]


class ScoreAnswer(TypedDict):
    type: Literal["score"]
    score: float
    confidence: float
    legend: dict[str, ContentValue]
    probabilities: dict[str, float]


class BoxCoordinates(TypedDict):
    top: float
    bottom: float
    left: float
    right: float


class BoxAnswer(TypedDict):
    type: Literal["box"]
    box: BoxCoordinates
    confidence: float


class SpanItem(TypedDict, total=False):
    text: str
    start: int
    end: int
    utf16_start: int
    utf16_end: int
    label: str
    confidence: float
    label_probabilities: dict[str, float]


class SpanAnswer(TypedDict):
    type: Literal["span"]
    mode: SpanMode
    target: str
    target_char_len: int
    present_prob: float
    spans: list[SpanItem]


Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer | BoxAnswer | SpanAnswer


class Usage(TypedDict):
    input_tokens: int


class SystemOneBody(TypedDict):
    model: str
    answers: dict[str, Answer]
    usage: Usage


class ModelCapabilities(TypedDict):
    vision: bool
    audio: bool
    box: bool
    span: bool
    router: bool


class HealthBody(TypedDict):
    status: Literal["ok"]
    device: str
    backend: Literal["rust-candle"]
    model: str
    capabilities: ModelCapabilities


# ---------------------------------------------------------------------------
# Errors & Observability Helpers
# ---------------------------------------------------------------------------


_TIMING_RE = re.compile(r"([a-zA-Z0-9_]+)\s*;\s*dur=([0-9]+(?:\.[0-9]+)?)")


def parse_server_timing(header_value: str | None) -> dict[str, float]:
    """Parse `Server-Timing: parse;dur=0.02, ..., infer;dur=3.47, total;dur=3.61` into ms floats."""
    if not header_value:
        return {}
    return {name: float(dur) for name, dur in _TIMING_RE.findall(header_value)}


def image_asset_from_file(path: str | Path, fmt: ImageFormat | None = None) -> ImageAsset:
    """Build an `ImageAsset` dict from a local image file."""
    p = Path(path)
    raw = p.read_bytes()
    inferred = fmt
    if inferred is None:
        ext = p.suffix.lstrip(".").lower()
        if ext in ("png", "jpg", "jpeg", "webp", "gif", "bmp"):
            inferred = ext  # type: ignore[assignment]
    asset: ImageAsset = {
        "type": "image",
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }
    if inferred is not None:
        asset["format"] = inferred
    return asset


class HerbAPIError(RuntimeError):
    """Raised on non-2xx HTTP responses from the Herb System One API."""

    def __init__(self, status: int, detail: Any, raw_body: str = "") -> None:
        self.status = status
        self.detail = detail
        self.raw_body = raw_body
        super().__init__(f"Herb API HTTP {status}: {detail}")


@dataclass(frozen=True)
class SystemOneResult:
    """Parsed `/v1/systemone` response with latency and proxy telemetry headers."""

    model: str
    answers: dict[str, Answer]
    usage: Usage
    server_timing_ms: dict[str, float] = field(default_factory=dict)
    upstream: str | None = None
    upstream_ms: float | None = None
    cache: str | None = None
    status: int = 200

    @property
    def infer_ms(self) -> float | None:
        return self.server_timing_ms.get("infer")

    @property
    def total_ms(self) -> float | None:
        return self.server_timing_ms.get("total")


# ---------------------------------------------------------------------------
# Zero-Dependency Client
# ---------------------------------------------------------------------------


class HerbClient:
    """Thin zero-dependency client for `POST /v1/systemone`, `GET /health`, and `GET /v1/models`."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "herb-python-client/1.2.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}{path}"
        headers = self._headers(extra_headers)
        data: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = resp.status
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body_text = resp.read().decode("utf-8")
                return status, resp_headers, json.loads(body_text)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                detail = parsed.get("detail", parsed)
            except json.JSONDecodeError:
                detail = raw or exc.reason
            raise HerbAPIError(exc.code, detail, raw) from exc

    def health(self) -> HealthBody:
        """Query `GET /health` for backend status and loaded capabilities."""
        _, _, body = self._request_json("GET", "/health")
        return body  # type: ignore[return-value]

    def models(self) -> list[dict[str, str]]:
        """Query `GET /v1/models` for available model names and aliases."""
        _, _, body = self._request_json("GET", "/v1/models")
        return list(body.get("models", []))

    def evaluate(
        self,
        *,
        model: str,
        state: ContentValue,
        questions: dict[str, Question],
        adapter: str | None = None,
        assets: dict[str, Asset] | None = None,
        high_res: bool | None = None,
        max_patches: int | None = None,
        long_context: bool = False,
        no_cache: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> SystemOneResult:
        """Call `POST /v1/systemone` and return typed answers + `Server-Timing` telemetry."""
        if assets is not None and not isinstance(assets, dict):
            raise TypeError("`assets` must be a dictionary mapping asset keys to asset objects (never a list).")

        payload: dict[str, Any] = {
            "model": model,
            "state": state,
            "questions": questions,
        }
        if adapter is not None:
            payload["adapter"] = adapter
        if assets is not None:
            payload["assets"] = assets
        if high_res is not None:
            payload["high_res"] = high_res
        if max_patches is not None:
            payload["max_patches"] = max_patches

        req_headers: dict[str, str] = {"X-Herb-Model": model}
        if assets:
            has_img = any(a.get("type") == "image" for a in assets.values())
            has_aud = any(a.get("type") == "audio" for a in assets.values())
            if has_img:
                req_headers["TypeSafe-Danger-Zone-Images"] = "true"
            if has_aud:
                req_headers["TypeSafe-Danger-Zone-Audio"] = "true"
        if long_context:
            req_headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        if no_cache:
            req_headers["Cache-Control"] = "no-store"
        if extra_headers:
            req_headers.update(extra_headers)

        status, resp_headers, body = self._request_json(
            "POST",
            "/v1/systemone",
            payload=payload,
            extra_headers=req_headers,
        )
        upstream_ms_raw = resp_headers.get("x-herb-upstream-ms")
        upstream_ms = float(upstream_ms_raw) if upstream_ms_raw and upstream_ms_raw.replace(".", "", 1).isdigit() else None

        return SystemOneResult(
            model=body["model"],
            answers=body["answers"],
            usage=body["usage"],
            server_timing_ms=parse_server_timing(resp_headers.get("server-timing")),
            upstream=resp_headers.get("x-herb-upstream"),
            upstream_ms=upstream_ms,
            cache=resp_headers.get("x-herb-cache"),
            status=status,
        )
