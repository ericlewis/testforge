# LangGraph System One Router & Verifier Nodes (`langgraph_herb_nodes.py`)

Drop-in LangGraph `StateGraph` nodes replacing slow generative guardrails with `<4 ms` `Herb-150M` System One passes (`0` generated tokens):

```
START
  └─▶ herb_route_node (`adapter: "router"`, 3.75 ms L4)
        ├─ "block" ─▶ block_node (jailbreak / hazard stopped before LLM)
        ├─ "tool"  ─▶ tool_node ─▶ herb_verify_node ─▶ END
        └─ "llm"   ─▶ llm_node  ─▶ herb_verify_node (`pii` + `hallucination` + `evidence`, <4 ms) ─▶ END
```

## Quickstart

```bash
export HERB_BASE_URL="https://herb.ericlewis.ai"
python3 examples/middleware/langgraph_router_guard/langgraph_herb_nodes.py
```

## Wiring into `langgraph.graph.StateGraph`

```python
from examples.middleware.langgraph_router_guard.langgraph_herb_nodes import build_langgraph_app

app = build_langgraph_app(
    llm_node=lambda s: {"draft_reply": call_my_llm(s["prompt"])},
    tool_node=lambda s: {"draft_reply": run_my_tool(s["prompt"])},
)
result = app.invoke({"prompt": "Check order #4410", "source_doc": "..."})
```
