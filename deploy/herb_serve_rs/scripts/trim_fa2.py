"""Trims `candle-flash-attn` 0.11.1 to non-causal unpaged inference kernels.

Covers:
- `head_dim=64` (BF16, unwindowed): SigLIP2 vision, Dasheng audio, Gemma4 vision (`eg2_vision`).
- `head_dim=128` (BF16/FP16, local window enabled): UltraBERT backbone.
- `head_dim=256` (BF16, local window enabled): EG2 sliding layers (`window=512`, 20 layers).
- `head_dim=512` (BF16, unwindowed): EG2 full-attention layers (`head_dim=512`, 4 layers).

Reduces CUDA compilation from 53 `.cu` files to 6 and disables dropout/alibi/softcap cross-products.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEW_KERNEL_FILES = """const KERNEL_FILES: [&str; 6] = [
    "kernels/flash_api.cu",
    "kernels/flash_fwd_hdim64_bf16_sm80.cu",
    "kernels/flash_fwd_hdim128_fp16_sm80.cu",
    "kernels/flash_fwd_hdim128_bf16_sm80.cu",
    "kernels/flash_fwd_hdim256_bf16_sm80.cu",
    "kernels/flash_fwd_hdim512_bf16_sm80.cu",
];"""

NEW_RUN_MHA_FWD = """void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
  const bool ok_64 = (params.d > 32 && params.d <= 64) && params.is_bf16;
  const bool ok_128 = (params.d > 96 && params.d <= 128);
  const bool ok_256 = (params.d > 192 && params.d <= 256) && params.is_bf16;
  const bool ok_512 = (params.d > 256 && params.d <= 512) && params.is_bf16
      && params.window_size_left < 0 && params.window_size_right < 0;
  if (params.block_table != nullptr || params.is_causal || !(ok_64 || ok_128 || ok_256 || ok_512)) {
    fprintf(
        stderr,
        "herb-serve slim flash-attn supports unpaged non-causal hdim=64/256/512(unwindowed) bf16 and hdim=128 bf16/fp16 (got d=%u, bf16=%d, causal=%d, paged=%d, ws=[%d,%d])\\n",
        params.d,
        params.is_bf16 ? 1 : 0,
        params.is_causal ? 1 : 0,
        params.block_table != nullptr ? 1 : 0,
        params.window_size_left,
        params.window_size_right
    );
    std::abort();
  }
  if (ok_64) {
      run_mha_fwd_<cutlass::bfloat16_t, 64, false>(params, stream);
  } else if (ok_128) {
      FP16_SWITCH(!params.is_bf16, [&] {
          run_mha_fwd_<elem_type, 128, false>(params, stream);
      });
  } else if (ok_256) {
      run_mha_fwd_<cutlass::bfloat16_t, 256, false>(params, stream);
  } else {
      run_mha_fwd_<cutlass::bfloat16_t, 512, false>(params, stream);
  }
}"""


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: trim_fa2.py <path-to-candle-flash-attn-dir>")
    root = Path(sys.argv[1]).resolve()

    build_rs = root / "build.rs"
    build_src = build_rs.read_text(encoding="utf-8")
    new_build_src, n_kf = re.subn(
        r"const KERNEL_FILES:\s*\[&str;\s*\d+\]\s*=\s*\[.*?\];",
        NEW_KERNEL_FILES,
        build_src,
        count=1,
        flags=re.DOTALL,
    )
    assert n_kf == 1, f"Failed to patch KERNEL_FILES in {build_rs}"
    build_rs.write_text(new_build_src, encoding="utf-8")

    flash_api = root / "kernels" / "flash_api.cu"
    api_src = flash_api.read_text(encoding="utf-8")
    new_api_src, n_fn = re.subn(
        r"void run_mha_fwd\(Flash_fwd_params &params, cudaStream_t stream\)\s*\{.*?\n\}",
        lambda _m: NEW_RUN_MHA_FWD,
        api_src,
        count=1,
        flags=re.DOTALL,
    )
    assert n_fn == 1, f"Failed to patch run_mha_fwd in {flash_api}"
    if "#include <cstdio>" not in new_api_src:
        new_api_src = "#include <cstdio>\n#include <cstdlib>\n" + new_api_src
    flash_api.write_text(new_api_src, encoding="utf-8")

    # Shrink CUDA template cross-product (matching upstream hdim512 pattern) so ptxas finishes in ~1-2 min:
    # - hdim=64 (SigLIP2 + Dasheng + EG2 vision): inference-only, no dropout/alibi/softcap/local-window
    # - hdim=128 (UltraBERT) & hdim=256 (EG2 sliding): inference-only, no dropout/alibi/softcap (keeps local window)
    # - hdim=512 (EG2 full): upstream already disables alibi/softcap/local; add FLASHATTENTION_DISABLE_DROPOUT
    for fname, defs in [
        (
            "flash_fwd_hdim64_bf16_sm80.cu",
            [
                "#define FLASHATTENTION_DISABLE_DROPOUT",
                "#define FLASHATTENTION_DISABLE_ALIBI",
                "#define FLASHATTENTION_DISABLE_SOFTCAP",
                "#define FLASHATTENTION_DISABLE_LOCAL",
            ],
        ),
        (
            "flash_fwd_hdim128_bf16_sm80.cu",
            [
                "#define FLASHATTENTION_DISABLE_DROPOUT",
                "#define FLASHATTENTION_DISABLE_ALIBI",
                "#define FLASHATTENTION_DISABLE_SOFTCAP",
            ],
        ),
        (
            "flash_fwd_hdim128_fp16_sm80.cu",
            [
                "#define FLASHATTENTION_DISABLE_DROPOUT",
                "#define FLASHATTENTION_DISABLE_ALIBI",
                "#define FLASHATTENTION_DISABLE_SOFTCAP",
            ],
        ),
        (
            "flash_fwd_hdim256_bf16_sm80.cu",
            [
                "#define FLASHATTENTION_DISABLE_DROPOUT",
                "#define FLASHATTENTION_DISABLE_ALIBI",
                "#define FLASHATTENTION_DISABLE_SOFTCAP",
            ],
        ),
        (
            "flash_fwd_hdim512_bf16_sm80.cu",
            [
                "#define FLASHATTENTION_DISABLE_DROPOUT",
                "#define FLASHATTENTION_DISABLE_ALIBI",
                "#define FLASHATTENTION_DISABLE_SOFTCAP",
                "#define FLASHATTENTION_DISABLE_LOCAL",
            ],
        ),
    ]:
        kp = root / "kernels" / fname
        ksrc = kp.read_text(encoding="utf-8")
        missing = [d for d in defs if d not in ksrc]
        if missing:
            kp.write_text("\n".join(missing) + "\n" + ksrc, encoding="utf-8")

    print(f"Trimmed candle-flash-attn in {root} to 6 hdim=64/128/256/512(bf16) inference-only .cu files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
