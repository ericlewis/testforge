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
import uuid
from collections.abc import Sequence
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


class _ModelCapabilitiesOptional(TypedDict, total=False):
    guardrail_tool: bool


class ModelCapabilities(_ModelCapabilitiesOptional):
    vision: bool
    audio: bool
    box: bool
    span: bool
    router: bool


class _HealthBodyOptional(TypedDict, total=False):
    cuda_graph: bool
    native_fp8: bool
    prefix_kv: bool
    prefix_kv_supported: bool


class HealthBody(_HealthBodyOptional):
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


def audio_asset_from_file(
    path: str | Path,
    fmt: str | None = None,
    sampling_rate: int | None = None,
) -> AudioAsset:
    """Build an `AudioAsset` dict from a local audio file (e.g. WAV, MP3, FLAC, OGG)."""
    p = Path(path)
    raw = p.read_bytes()
    inferred = fmt
    if inferred is None:
        ext = p.suffix.lstrip(".").lower()
        if ext:
            inferred = ext
    asset: AudioAsset = {
        "type": "audio",
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }
    if inferred is not None:
        asset["format"] = inferred
    if sampling_rate is not None:
        asset["sampling_rate"] = sampling_rate
    return asset


def audio_asset_from_pcm(
    samples: Sequence[float] | Sequence[Sequence[float]],
    sampling_rate: int = 16000,
) -> AudioAsset:
    """Build an `AudioAsset` dict from normalized float PCM samples (`[-1.0, 1.0]`)."""
    if sampling_rate <= 0:
        raise ValueError("`sampling_rate` must be a positive integer.")
    if samples and isinstance(samples[0], Sequence) and not isinstance(samples[0], (str, bytes)):
        array: list[float] | list[list[float]] = [
            [float(x) for x in ch] for ch in samples  # type: ignore[union-attr]
        ]
    else:
        array = [float(x) for x in samples]  # type: ignore[arg-type]
    return {
        "type": "audio",
        "sampling_rate": sampling_rate,
        "array": array,
    }


def _encode_multipart_form_data(
    request_payload: dict[str, Any],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[str, bytes]:
    """Encode a `request` JSON part + binary parts into RFC 7578 `multipart/form-data`."""
    boundary = f"----herb-boundary-{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    req_json = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
    chunks.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="request"; filename="request.json"\r\n'
            "Content-Type: application/json; charset=utf-8\r\n\r\n"
        ).encode("utf-8")
        + req_json
        + b"\r\n"
    )

    for part_name, (filename, raw_bytes, mime) in files.items():
        safe_part = part_name.replace('"', "")
        safe_file = filename.replace('"', "")
        content_type = mime or "application/octet-stream"
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{safe_part}"; filename="{safe_file}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + raw_bytes
            + b"\r\n"
        )

    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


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
    truncated: bool | None = None
    max_seq_len: int | None = None
    dropped_state_tokens: int | None = None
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

    def _send_request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        url = f"{self.base_url}{path}"
        headers = self._headers(extra_headers)
        if content_type is not None:
            headers["Content-Type"] = content_type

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

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        data: bytes | None = None
        content_type: str | None = None
        if payload is not None:
            content_type = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._send_request(
            method,
            path,
            data=data,
            content_type=content_type,
            extra_headers=extra_headers,
        )

    @staticmethod
    def _build_evaluate_payload_and_headers(
        *,
        model: str,
        state: ContentValue,
        questions: dict[str, Question],
        adapter: str | None,
        assets: dict[str, Asset] | None,
        high_res: bool | None,
        max_patches: int | None,
        long_context: bool,
        no_cache: bool,
        extra_headers: dict[str, str] | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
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
        return payload, req_headers

    @staticmethod
    def _to_systemone_result(
        status: int,
        resp_headers: dict[str, str],
        body: dict[str, Any],
    ) -> SystemOneResult:
        upstream_ms_raw = resp_headers.get("x-herb-upstream-ms")
        upstream_ms = float(upstream_ms_raw) if upstream_ms_raw and upstream_ms_raw.replace(".", "", 1).isdigit() else None
        truncated_raw = resp_headers.get("x-herb-truncated")
        truncated = (
            True
            if truncated_raw == "true"
            else False
            if truncated_raw == "false"
            else None
        )
        max_seq_len_raw = resp_headers.get("x-herb-max-seq-len")
        max_seq_len = int(max_seq_len_raw) if max_seq_len_raw and max_seq_len_raw.strip().isdigit() else None
        dropped_raw = resp_headers.get("x-herb-dropped-state-tokens")
        dropped_state_tokens = int(dropped_raw) if dropped_raw and dropped_raw.strip().isdigit() else None
        return SystemOneResult(
            model=body["model"],
            answers=body["answers"],
            usage=body["usage"],
            server_timing_ms=parse_server_timing(resp_headers.get("server-timing")),
            upstream=resp_headers.get("x-herb-upstream"),
            upstream_ms=upstream_ms,
            cache=resp_headers.get("x-herb-cache"),
            truncated=truncated,
            max_seq_len=max_seq_len,
            dropped_state_tokens=dropped_state_tokens,
            status=status,
        )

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
        """Call `POST /v1/systemone` with JSON body and return typed answers + `Server-Timing` telemetry."""
        payload, req_headers = self._build_evaluate_payload_and_headers(
            model=model,
            state=state,
            questions=questions,
            adapter=adapter,
            assets=assets,
            high_res=high_res,
            max_patches=max_patches,
            long_context=long_context,
            no_cache=no_cache,
            extra_headers=extra_headers,
        )
        status, resp_headers, body = self._request_json(
            "POST",
            "/v1/systemone",
            payload=payload,
            extra_headers=req_headers,
        )
        return self._to_systemone_result(status, resp_headers, body)

    def evaluate_multipart(
        self,
        *,
        model: str,
        state: ContentValue,
        questions: dict[str, Question],
        files: dict[str, tuple[str, bytes, str]],
        assets: dict[str, Asset] | None = None,
        adapter: str | None = None,
        high_res: bool | None = None,
        max_patches: int | None = None,
        long_context: bool = False,
        no_cache: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> SystemOneResult:
        """Call `POST /v1/systemone` using `multipart/form-data` (`request` JSON + binary parts referenced via `assets.<k>.part`)."""
        payload, req_headers = self._build_evaluate_payload_and_headers(
            model=model,
            state=state,
            questions=questions,
            adapter=adapter,
            assets=assets,
            high_res=high_res,
            max_patches=max_patches,
            long_context=long_context,
            no_cache=no_cache,
            extra_headers=extra_headers,
        )
        content_type, body_bytes = _encode_multipart_form_data(payload, files)
        status, resp_headers, body = self._send_request(
            "POST",
            "/v1/systemone",
            data=body_bytes,
            content_type=content_type,
            extra_headers=req_headers,
        )
        return self._to_systemone_result(status, resp_headers, body)
