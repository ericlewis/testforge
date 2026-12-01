import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.span_head import (
    SpanBilinearHead,
    TaskLoRALinear,
    candidates_from_head,
    compute_span_loss,
    decode_spans,
    export_span_adapter_state_dict,
    load_span_adapter_state_dict,
    task_lora_context,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = TaskLoRALinear(nn.Linear(16, 16), ["ner", "pii"], rank=4, alpha=8)

    def forward(self, x):
        return self.q(x)


def _randomize(m, name):
    with torch.no_grad():
        m.q.lora_B[name].normal_()


def test_task_lora_none_is_exact_base():
    torch.manual_seed(0)
    m = Tiny()
    _randomize(m, "ner")
    x = torch.randn(3, 5, 16)
    ref = F.linear(x, m.q.weight, m.q.bias)
    assert (m(x) - ref).abs().max().item() == 0.0
    with task_lora_context("ner"):
        assert (m(x) - ref).abs().max().item() > 0
    assert (m(x) - ref).abs().max().item() == 0.0  # context restored


def test_adapters_independent():
    torch.manual_seed(0)
    m = Tiny()
    _randomize(m, "ner")
    x = torch.randn(2, 16)
    base = m(x)
    with task_lora_context("pii"):
        assert torch.equal(m(x), base)  # pii B is zero
    with task_lora_context("ner"):
        assert not torch.equal(m(x), base)


def test_adapter_safetensors_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = Tiny()
    _randomize(m, "ner")
    p = tmp_path / "adapters" / "span_ner.safetensors"
    sd = export_span_adapter_state_dict(m, "ner", path=p)
    assert set(sd) == {"q.lora_A", "q.lora_B"}
    assert all(v.dtype == torch.bfloat16 for v in sd.values())
    m2 = Tiny()
    m2.q.weight.data.copy_(m.q.weight)
    m2.q.bias.data.copy_(m.q.bias)
    assert load_span_adapter_state_dict(m2, "ner", p) == ["q.lora_A", "q.lora_B"]
    x = torch.randn(2, 16)
    with task_lora_context("ner"):
        assert torch.allclose(m(x), m2(x), atol=0.1, rtol=0.05)
    assert torch.equal(m2.q.lora_A["ner"].to(torch.bfloat16), sd["q.lora_A"])


def test_head_forward_backward_and_mask():
    torch.manual_seed(0)
    head = SpanBilinearHead(32, 16, max_span_tokens=3)
    h = torch.randn(2, 6, 32, requires_grad=True)
    mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2], dtype=torch.bool)
    out = head(h, mask, torch.randn(2, 3, 32))
    assert out["start_logits"].shape == (2, 6)
    assert out["pair_logits"].shape == (2, 6, 6)
    assert out["label_logits"].shape == (2, 6, 6, 3)
    v = out["valid_mask"]
    for i in range(6):
        for j in range(6):
            assert bool(v[0, i, j]) == (0 <= j - i <= 2)
    assert not v[1, :, 4:].any() and not v[1, 4:, :].any()
    gold = torch.zeros(2, 6, 6)
    gold[0, 1, 2] = 1
    lab = torch.zeros(2, 6, 6, dtype=torch.long)
    lab[0, 1, 2] = 2
    losses = compute_span_loss(out, gold, lab)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"]) and h.grad.abs().sum() > 0
    assert head.biaffine.grad is not None and head.present.weight.grad is not None


def test_present_prob_temperature_and_empty_loss():
    head = SpanBilinearHead(16, 8)
    h = torch.randn(1, 4, 16)
    p1 = head(h)["present_prob"].item()
    head.cal_span_T.fill_(4.0)
    out = head(h)
    assert abs(out["present_prob"].item() - torch.sigmoid(out["present_logit"] / 4.0).item()) < 1e-6
    assert abs(out["present_prob"].item() - 0.5) < abs(p1 - 0.5) + 1e-9
    empty = compute_span_loss(out, torch.zeros(1, 4, 4))
    assert torch.isfinite(empty["loss"]) and empty["label"].item() == 0.0


def test_candidates_from_head():
    head = SpanBilinearHead(16, 8)
    out = head(torch.randn(1, 3, 16), None, torch.randn(1, 2, 16))
    c = candidates_from_head(out, [(0, 3), (4, 7), (8, 10)], ["a", "b"], min_confidence=0.0)
    assert c and all(x["label"] in "ab" and x["start"] < x["end"] for x in c)


def _check(res, text):
    assert res["target_char_len"] == len(text)
    for s in res["spans"]:
        assert 0 <= s["start"] < s["end"] <= len(text)
        assert s["text"] == text[s["start"] : s["end"]]


def test_decode_ascii_multiline_quotes_markers():
    t = 'He said "hi"\nto Dr. Maya Lin\tnow'
    a = t.index("Dr.")
    cands = [
        {"start": 8, "end": 12, "confidence": 0.9, "label": "q"},  # "hi"
        {"start": a - 1, "end": a + 12, "confidence": 0.95, "label": "person"},  # leading ws
    ]
    r = decode_spans(t, cands, mode="ner", target="doc", present_prob=0.99)
    _check(r, t)
    assert [s["text"] for s in r["spans"]] == ['"hi"', "Dr. Maya Lin"]
    assert r["type"] == "span" and r["mode"] == "ner" and r["target"] == "doc"
    assert all("utf16_start" not in s for s in r["spans"])
    # BPE markers
    t2 = "x Ġfoo ▁bar"
    r2 = decode_spans(t2, [{"start": 1, "end": 6, "confidence": 1.0}, {"start": 7, "end": 11, "confidence": 1.0}])
    _check(r2, t2)
    assert [s["text"] for s in r2["spans"]] == ["foo", "bar"]
    assert r2["spans"][0]["label"] == "custom"


def test_decode_emoji_utf16_and_bytes():
    t = "🚀 Dr. Maya Lin — $4,200"
    a = t.index("Dr.")
    b = a + len("Dr. Maya Lin")
    m = t.index("$")
    r = decode_spans(t, [{"start": a, "end": b, "confidence": 0.9, "label": "person"},
                         {"start": m, "end": len(t), "confidence": 0.8, "label": "money"}])
    _check(r, t)
    s0, s1 = r["spans"]
    assert (s0["start"], s0["end"]) == (2, 14) and (s0["utf16_start"], s0["utf16_end"]) == (3, 15)
    assert s1["text"] == "$4,200" and s1["utf16_start"] == s1["start"] + 1
    # byte offsets (Rust tokenizers) give identical output
    bs = len(t[:a].encode()); be = len(t[:b].encode())
    rb = decode_spans(t, [{"start": bs, "end": be, "confidence": 0.9, "label": "person"}], offset_unit="byte")
    assert rb["spans"][0]["start"] == 2 and rb["spans"][0]["utf16_end"] == 15
    # BMP-only: em-dash must not trigger utf16 fields
    t3 = "a — b"
    r3 = decode_spans(t3, [{"start": 2, "end": 3, "confidence": 1.0}])
    assert "utf16_start" not in r3["spans"][0]


def test_decode_nms_max_spans_threshold_empty():
    t = "abcdefghij"
    c = [
        {"start": 0, "end": 5, "confidence": 0.9, "label": "x"},
        {"start": 3, "end": 8, "confidence": 0.8, "label": "x"},
        {"start": 2, "end": 4, "confidence": 0.7, "label": "y"},
        {"start": 8, "end": 10, "confidence": 0.6, "label": "x"},
        {"start": 6, "end": 7, "confidence": 0.1, "label": "x"},
    ]
    r = decode_spans(t, c)
    assert [(s["start"], s["end"]) for s in r["spans"]] == [(0, 5), (8, 10)]
    r = decode_spans(t, c, allow_overlap=True)
    assert [(s["start"], s["end"], s["label"]) for s in r["spans"]] == [(0, 5, "x"), (2, 4, "y"), (8, 10, "x")]
    r = decode_spans(t, c, allow_overlap=True, max_spans=2)
    assert [(s["start"], s["end"]) for s in r["spans"]] == [(0, 5), (2, 4)]
    _check(r, t)
    # sort ties: same start -> higher confidence first
    r = decode_spans(t, [{"start": 0, "end": 2, "confidence": 0.6, "label": "a"},
                         {"start": 0, "end": 3, "confidence": 0.9, "label": "b"}], allow_overlap=True)
    assert [s["label"] for s in r["spans"]] == ["b", "a"]
    r = decode_spans(t, c, threshold=0.99, present_prob=0.04)
    assert r["spans"] == [] and r["present_prob"] == 0.04
    assert decode_spans("", [])["spans"] == []
