"""Standalone FastAPI ASGI server wrapping `EndpointHandler` for HF Custom Container Endpoints."""

from __future__ import annotations

import hmac
import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from handler import EndpointHandler  # noqa: E402

ContentValue = Union[str, dict[str, Any], list[Any]]

_MAX_MULTIPART_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB per file
_MAX_MULTIPART_TOTAL_BYTES = 50 * 1024 * 1024  # 50 MiB total across parts


class NoulCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true: ContentValue | None = None
    false: ContentValue | None = None


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: ContentValue | None = None
    criteria: NoulCriteria | None = None


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: ContentValue | None = None
    criteria: dict[str, ContentValue | None] = Field(..., min_length=1, max_length=255)


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: ContentValue | None = None
    criteria: list[ContentValue] = Field(..., min_length=1, max_length=10)


class BoxQuestion(BaseModel):
    type: Literal["box"]
    instructions: ContentValue | None = None


Question = Annotated[
    Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, BoxQuestion],
    Field(discriminator="type"),
]


class Asset(BaseModel):
    type: Literal["image", "audio"]
    format: Literal["png", "jpg", "jpeg", "webp", "wav", "flac", "ogg", "mp3"] | None = None
    data_base64: str | None = None
    part: str | None = None
    sampling_rate: int | None = None


class SystemOneRequest(BaseModel):
    model: str = Field(..., min_length=1)
    state: ContentValue
    questions: dict[str, Question] = Field(..., min_length=1)
    assets: dict[str, Asset] | None = Field(default=None, min_length=1)
    high_res: bool | None = None
    max_patches: int | None = None


class NoulAnswer(BaseModel):
    type: Literal["noul"]
    noul: float


class ChoiceAnswer(BaseModel):
    type: Literal["choice"]
    choice: str
    confidence: float
    probabilities: dict[str, float]


class ScoreAnswer(BaseModel):
    type: Literal["score"]
    score: float
    confidence: float
    legend: dict[str, ContentValue]
    probabilities: dict[str, float]


class BoxCoordinates(BaseModel):
    top: float
    bottom: float
    left: float
    right: float


class BoxAnswer(BaseModel):
    type: Literal["box"]
    box: BoxCoordinates
    confidence: float | None = None


Answer = Annotated[
    Union[NoulAnswer, ChoiceAnswer, ScoreAnswer, BoxAnswer],
    Field(discriminator="type"),
]


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class SystemOneResponse(BaseModel):
    model: str
    answers: dict[str, Answer]
    usage: Usage


class ModelMetadata(BaseModel):
    name: str
    description: str
    release_date: str


class ModelMetadataList(BaseModel):
    models: list[ModelMetadata]


class HTTPBadRequestError(BaseModel):
    detail: str | dict[str, Any]


class ValidationErrorItem(BaseModel):
    loc: list[str | int]
    msg: str
    type: str
    input: Any = None
    ctx: dict[str, Any] | None = None


class HTTPValidationError(BaseModel):
    detail: list[ValidationErrorItem]


_bearer_scheme = HTTPBearer(auto_error=False)


def _configured_api_keys() -> list[str]:
    keys: list[str] = []
    single = (os.environ.get("HERB_API_KEY") or "").strip()
    if single:
        keys.append(single)
    multi = os.environ.get("HERB_API_KEYS") or ""
    for part in multi.split(","):
        val = part.strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def _is_bearer_authorized(scheme: str | None, token: str | None) -> bool:
    keys = _configured_api_keys()
    if not keys:
        return True
    if not scheme or scheme.lower() != "bearer" or not token:
        return False
    return any(hmac.compare_digest(token, k) for k in keys)


def _require_bearer_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> None:
    scheme = credentials.scheme if credentials is not None else None
    token = credentials.credentials if credentials is not None else None
    if not _is_bearer_authorized(scheme, token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Bearer API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _resolve_model_dir() -> str:
    env_dir = (os.environ.get("HF_MODEL_DIR") or "").strip()
    if env_dir:
        return env_dir
    if Path("/repository/config.json").is_file():
        return "/repository"
    return str(_HERE)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    app_instance.state.ready = False
    app_instance.state.error = None
    app_instance.state.handler = None
    try:
        model_dir = _resolve_model_dir()
        app_instance.state.handler = EndpointHandler(model_dir)
        app_instance.state.ready = True
    except Exception as exc:  # pragma: no cover - surfaced via /health and startup logs
        app_instance.state.error = f"{type(exc).__name__}: {exc}"
        raise
    yield


def _decompress_zstd(raw: bytes, *, max_bytes: int) -> bytes:
    """Decompresses a zstd request body (supports Python 3.14 stdlib and `zstandard`) with a size cap."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        decompressor = stdlib_zstd.ZstdDecompressor()
        out = decompressor.decompress(raw, max_length=max_bytes + 1)
        if len(out) > max_bytes or not decompressor.eof:
            raise OverflowError("Decompressed zstd body exceeds size limit.")
        return out
    except ImportError:
        pass

    import zstandard as zstd  # type: ignore[import-not-found]

    dctx = zstd.ZstdDecompressor()
    chunks: list[bytes] = []
    total = 0
    with dctx.stream_reader(io.BytesIO(raw)) as reader:
        while True:
            chunk = reader.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OverflowError("Decompressed zstd body exceeds size limit.")
            chunks.append(chunk)
    return b"".join(chunks)


class _ZstdRequestMiddleware:
    """Pure ASGI middleware that transparently inflates `Content-Encoding: zstd` request bodies."""

    def __init__(self, asgi_app: Any) -> None:
        self.asgi_app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.asgi_app(scope, receive, send)
            return

        headers = list(scope.get("headers") or [])
        encoding_val = ""
        for k, v in headers:
            if k.lower() == b"content-encoding":
                encoding_val = v.decode("latin-1").strip().lower()
                break

        if encoding_val != "zstd":
            await self.asgi_app(scope, receive, send)
            return

        raw_chunks: list[bytes] = []
        raw_total = 0
        while True:
            msg = await receive()
            if msg.get("type") == "http.disconnect":
                return
            body = msg.get("body", b"")
            if body:
                raw_total += len(body)
                if raw_total > _MAX_MULTIPART_TOTAL_BYTES:
                    resp = JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": "Compressed request body exceeds 50 MiB limit."},
                    )
                    await resp(scope, receive, send)
                    return
                raw_chunks.append(body)
            if not msg.get("more_body", False):
                break

        try:
            decompressed = _decompress_zstd(b"".join(raw_chunks), max_bytes=_MAX_MULTIPART_TOTAL_BYTES)
        except OverflowError as exc:
            resp = JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={"detail": str(exc)},
            )
            await resp(scope, receive, send)
            return
        except Exception as exc:
            resp = JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": f"Invalid zstd request body: {exc}"},
            )
            await resp(scope, receive, send)
            return

        new_headers = [
            (k, v)
            for k, v in headers
            if k.lower() not in (b"content-encoding", b"content-length")
        ]
        new_headers.append((b"content-length", str(len(decompressed)).encode("ascii")))
        new_scope = dict(scope)
        new_scope["headers"] = new_headers

        body_sent = False

        async def _inflated_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": decompressed, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.asgi_app(new_scope, _inflated_receive, send)


app = FastAPI(title="Herb Typed Decision Server", lifespan=lifespan)


def _validate_danger_zone_header(request: Request, header_name: str) -> bool:
    val = request.headers.get(header_name)
    if val is None:
        return False
    if val != "true":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=[
                {
                    "loc": ["header", header_name],
                    "msg": "Input should be 'true'",
                    "type": "literal_error",
                    "input": val,
                }
            ],
        )
    return True


@app.middleware("http")
async def _handle_systemone_multipart(request: Request, call_next):
    content_type = (request.headers.get("content-type") or "").lower()
    if (
        request.method == "POST"
        and request.url.path == "/v1/systemone"
        and content_type.startswith("multipart/form-data")
    ):
        auth_header = request.headers.get("authorization") or ""
        parts = auth_header.split(None, 1)
        scheme = parts[0] if len(parts) == 2 else None
        token = parts[1].strip() if len(parts) == 2 else None
        if not _is_bearer_authorized(scheme, token):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing Bearer API key."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        if not getattr(app.state, "ready", False) or getattr(app.state, "handler", None) is None:
            detail = getattr(app.state, "error", None) or "Model is still initializing"
            return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": detail})

        handler: EndpointHandler = app.state.handler
        if not handler.supports_vision and not handler.supports_audio:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "detail": (
                        "Image assets and multipart/form-data requests require a vision-language model "
                        "and are not supported by this text-only model."
                    )
                },
            )

        try:
            danger_zone_images = _validate_danger_zone_header(request, "TypeSafe-Danger-Zone-Images")
            long_context = _validate_danger_zone_header(request, "TypeSafe-Danger-Zone-Long-Context")
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

        form = None
        try:
            form = await request.form()
            req_part = form.get("request")
            if req_part is None:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Multipart /v1/systemone request must include a 'request' JSON part."},
                )
            if hasattr(req_part, "read"):
                req_bytes = await req_part.read()
                if len(req_bytes) > _MAX_MULTIPART_FILE_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": "Multipart 'request' part exceeds 25 MiB limit."},
                    )
                req_raw: str | bytes = req_bytes
            else:
                req_raw = str(req_part)

            try:
                parsed_req = SystemOneRequest.model_validate_json(req_raw)
            except ValidationError as exc:
                return JSONResponse(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    content={"detail": exc.errors(include_url=False)},
                )

            multipart_files: dict[str, bytes] = {}
            total_bytes = 0
            for key, val in form.multi_items():
                if key == "request":
                    continue
                if hasattr(val, "read"):
                    data = await val.read()
                else:
                    data = str(val).encode("utf-8")
                if len(data) > _MAX_MULTIPART_FILE_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": f"Multipart part {key!r} exceeds 25 MiB limit."},
                    )
                total_bytes += len(data)
                if total_bytes > _MAX_MULTIPART_TOTAL_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": "Multipart payload exceeds 50 MiB total limit."},
                    )
                multipart_files[key] = data

            try:
                result = handler.systemone(
                    parsed_req.model_dump(exclude_none=False),
                    long_context=long_context,
                    danger_zone_images=danger_zone_images,
                    multipart_files=multipart_files,
                )
            except ValueError as exc:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": _format_bad_request_detail(exc)},
                )
            return JSONResponse(content=result)
        finally:
            if form is not None:
                await form.close()

    return await call_next(request)


def _format_bad_request_detail(exc: ValueError) -> str:
    """Normalize context-overflow errors so external HTTP runners (e.g. decision_index) classify them as capacity limits."""
    msg = str(exc)
    if "exceeds max_seq_len" in msg and "maximum context length" not in msg.lower():
        return f"{msg} (exceeds maximum context length)"
    return msg


def _get_ready_handler() -> EndpointHandler:
    if not getattr(app.state, "ready", False) or getattr(app.state, "handler", None) is None:
        detail = getattr(app.state, "error", None) or "Model is still initializing"
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return app.state.handler


def _invoke(payload: dict[str, Any], *, default_kind: str | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    handler = _get_ready_handler()
    req = dict(payload)
    if default_kind is not None and "kind" not in req and "type" not in req:
        req["kind"] = default_kind
    try:
        return handler(req)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_format_bad_request_detail(exc)) from exc


@app.get("/health")
def health(response: Response) -> dict[str, Any]:
    if not getattr(app.state, "ready", False) or getattr(app.state, "handler", None) is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        err = getattr(app.state, "error", None)
        return {"status": "error" if err else "loading", "detail": err}
    return app.state.handler.health_info()


@app.get(
    "/v1/models",
    response_model=ModelMetadataList,
    responses={400: {"model": HTTPBadRequestError}, 422: {"model": HTTPValidationError}},
    dependencies=[Depends(_require_bearer_auth)],
)
def v1_models() -> dict[str, Any]:
    handler = _get_ready_handler()
    return handler.list_models()


@app.post(
    "/v1/systemone",
    response_model=SystemOneResponse,
    responses={400: {"model": HTTPBadRequestError}, 422: {"model": HTTPValidationError}},
    dependencies=[Depends(_require_bearer_auth)],
)
def v1_systemone(
    payload: SystemOneRequest,
    typesafe_danger_zone_images: Annotated[Literal["true"] | None, Header(alias="TypeSafe-Danger-Zone-Images")] = None,
    typesafe_danger_zone_long_context: Annotated[
        Literal["true"] | None, Header(alias="TypeSafe-Danger-Zone-Long-Context")
    ] = None,
) -> dict[str, Any]:
    handler = _get_ready_handler()
    try:
        return handler.systemone(
            payload.model_dump(exclude_none=False),
            long_context=(typesafe_danger_zone_long_context == "true"),
            danger_zone_images=(typesafe_danger_zone_images == "true"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_format_bad_request_detail(exc)) from exc


@app.post("/", dependencies=[Depends(_require_bearer_auth)])
def predict(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/predict", dependencies=[Depends(_require_bearer_auth)])
def v1_predict(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/decide", dependencies=[Depends(_require_bearer_auth)])
def v1_decide(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/choose", dependencies=[Depends(_require_bearer_auth)])
def v1_choose(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="choice")


@app.post("/v1/verify", dependencies=[Depends(_require_bearer_auth)])
def v1_verify(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="noul")


@app.post("/v1/score", dependencies=[Depends(_require_bearer_auth)])
def v1_score(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="score")


@app.post("/v1/ask_many", dependencies=[Depends(_require_bearer_auth)])
def v1_ask_many(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/decide_batch", dependencies=[Depends(_require_bearer_auth)])
def v1_decide_batch(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


# Register outermost so `Content-Encoding: zstd` is inflated before both multipart middleware and JSON parsing.
app.add_middleware(_ZstdRequestMiddleware)
