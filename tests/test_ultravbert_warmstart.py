import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.herb_omni_v3 import ModalityLoRALinear, modality_lora_context
from testforge.modeling.ultravbert_warmstart import (
    UltraVBertConnector,
    init_modality_lora_from_backbone_delta,
    pixel_shuffle,
    remap_ultravbert_state_dict,
    tile_2x2_plus_global,
)


def test_connector_512px_shapes_and_grad():
    c = UltraVBertConnector()
    assert c.proj.weight.shape == (768, 12288)
    x = torch.randn(2, 1024, 768, requires_grad=True)
    out, skip = c(x, return_skip=True)
    assert out.shape == (2, 64, 768) and skip.shape == (2, 1024, 768)
    out.sum().backward()
    assert x.grad is not None and c.proj.weight.grad is not None


def test_pixel_shuffle_layout():
    x = torch.arange(16 * 2, dtype=torch.float32).view(1, 16, 2)  # 4x4 grid, C=2
    y = pixel_shuffle(x, 2)
    assert y.shape == (1, 4, 8)
    g = x.view(4, 4, 2)
    # output token (0,0) gathers the top-left 2x2 block
    assert set(y[0, 0].tolist()) == set(g[:2, :2].reshape(-1).tolist())


def test_connector_tiled_320_tokens():
    c = UltraVBertConnector()
    tiles = tile_2x2_plus_global(torch.randn(1, 3, 1024, 1024))
    assert tiles.shape == (1, 5, 3, 512, 512)
    out = c.forward_tiled(torch.randn(1, 5, 1024, 768))
    assert out.shape == (1, 320, 768)


def test_remap_chw_to_hwc_matches_conv2d():
    w = torch.randn(768, 3, 16, 16)
    b = torch.randn(768)
    pe = torch.randn(1024, 768)
    sd = {
        "model.vision_model.embeddings.patch_embedding.weight": w,
        "model.vision_model.embeddings.patch_embedding.bias": b,
        "model.vision_model.embeddings.position_embedding.weight": pe,
        "model.vision_model.head.probe": torch.zeros(1),
        "connector.modality_projection.proj.weight": torch.randn(768, 12288),
        "connector.norm.weight": torch.ones(768),
        "text_model.embed_tokens.weight": torch.zeros(4, 768),
    }
    exp = {"vision_encoder.embeddings.patch_embedding.weight": (768, 768),
           "vision_projector.proj.weight": (768, 12288)}
    out, rep = remap_ultravbert_state_dict(sd, expected_shapes=exp)
    k = "vision_encoder.embeddings.patch_embedding.weight"
    assert out[k].shape == (768, 768) and rep.hwc_permuted_keys == [k]
    assert rep.shape_verified == 2 and not rep.shape_mismatch
    assert len(rep.mapped_keys) == 5 and len(rep.skipped_keys) == 2
    assert out["vision_projector.norm.weight"].shape == (768,)
    # one 32x32 image -> 2x2 patches; HWC patchify then Linear == Conv2d
    img = torch.randn(1, 3, 32, 32)
    ref = F.conv2d(img, w, b, stride=16).flatten(2).transpose(1, 2)  # [1,4,768]
    patches = img.view(3, 2, 16, 2, 16).permute(1, 3, 2, 4, 0).reshape(4, 768)  # [hp,wp,16,16,3]
    got = F.linear(patches, out[k], out["vision_encoder.embeddings.patch_embedding.bias"])
    assert (got - ref[0]).abs().max() / ref.abs().max() < 1e-5
    # naive reshape must differ (guards against scrambling)
    assert (F.linear(patches, w.reshape(768, 768), b) - ref[0]).abs().max() > 1e-2


class _Block(nn.Module):
    def __init__(self, d=16, rank=4):
        super().__init__()
        self.q_proj = ModalityLoRALinear(nn.Linear(d, d, bias=False), rank=rank, alpha=8.0)
        self.down_proj = ModalityLoRALinear(nn.Linear(d, d, bias=True), rank=rank, alpha=8.0)

    def forward(self, x):
        return self.down_proj(self.q_proj(x))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList([_Block(), _Block()])
        self.audio = nn.Linear(16, 16)  # stand-in for Dasheng projector


def _uvb_from(model, delta_rank):
    sd = {}
    for n, m in model.named_modules():
        if isinstance(m, ModalityLoRALinear):
            d = torch.randn(m.out_features, delta_rank) @ torch.randn(delta_rank, m.in_features)
            sd[n.replace("backbone.", "text_model.", 1) + ".weight"] = m.weight.detach() + d
    return sd


def test_svd_lora_init_exact_and_invariants():
    torch.manual_seed(0)
    m = _Model()
    base = {k: v.clone() for k, v in m.state_dict().items() if not k.endswith(("lora_A", "lora_B"))}
    audio = {k: v.clone() for k, v in m.audio.state_dict().items()}
    uvb = _uvb_from(m, delta_rank=3)  # rank(Delta)=3 <= r=4
    x = torch.randn(5, 16)
    with modality_lora_context(active=False):
        y0 = m.backbone.layers[0](x)
    rep = init_modality_lora_from_backbone_delta(m, uvb, base_state=None)
    assert len(rep.initialized) == 4 and not rep.missing
    assert max(rep.rel_error.values()) < 1e-5
    # base untouched
    for k, v in base.items():
        assert torch.equal(m.state_dict()[k], v)
    for k, v in audio.items():
        assert torch.equal(m.audio.state_dict()[k], v)
    with modality_lora_context(active=False):
        assert (m.backbone.layers[0](x) - y0).abs().max().item() == 0.0
    # active=True ~= W_uvb forward
    with modality_lora_context(active=True):
        got = m.backbone.layers[0](x)
    q = uvb["text_model.layers.0.q_proj.weight"]
    dw = uvb["text_model.layers.0.down_proj.weight"]
    ref = F.linear(F.linear(x, q), dw, m.backbone.layers[0].down_proj.bias)
    assert (got - ref).abs().max() < 1e-4


def test_svd_lora_init_scale_and_truncation():
    torch.manual_seed(1)
    m = _Model()
    uvb = _uvb_from(m, delta_rank=10)  # needs truncation at r=4
    rep = init_modality_lora_from_backbone_delta(m, uvb, init_scale=0.5)
    assert all(0 < e < 1 for e in rep.rel_error.values())
    lin = m.backbone.layers[1].q_proj
    delta = uvb["text_model.layers.1.q_proj.weight"] - lin.weight
    u, s, vh = torch.linalg.svd(delta)
    best = 0.5 * (u[:, :4] * s[:4]) @ vh[:4]
    assert (lin._delta_weight() - best).abs().max() < 1e-4
