# Python LLM Guard & ASGI Middleware (`herb_middleware.py`)

Zero-dependency Python middleware wrapping any System Two LLM function (`OpenAI`, `Anthropic`, `Gemini`, local vLLM) or FastAPI/Starlette ASGI app with two `<4 ms` System One passes (`0` generated tokens):

1. **Pre-LLM (`adapter: "router"`):** Blocks prompt injection / jailbreaks (`3.75 ms` live L4 p50) before spending System Two tokens, and surfaces calibrated `tool_need` / `pii_present` signals.
2. **Post-LLM (`type: "span"`):** Runs `pii` (`3.92 ms`), `hallucination` (`3.79 ms`), and `evidence` (`3.68 ms`, `0.9123` Exact F1) in one parallel `/v1/systemone` request, redacting PII via exact `[start, end)` offsets and returning verbatim citations.

## Quickstart

```bash
export HERB_BASE_URL="https://herb.ericlewis.ai"
export HERB_API_KEY="your-api-key"   # optional on unauthenticated endpoints
python3 examples/middleware/python_llm_guard/herb_middleware.py
```

## FastAPI / Starlette Drop-In

```python
from fastapi import FastAPI
from examples.middleware.python_llm_guard.herb_middleware import HerbMiddleware, make_asgi_prompt_guard

app = FastAPI()
guarded_app = make_asgi_prompt_guard(app, middleware=HerbMiddleware())
```

Every `/v1/systemone` call returns `Server-Timing` and `usage: {"input_tokens": N}` only.
