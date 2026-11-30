"""Trims `candle-flash-attn` 0.11.1 to only non-causal unpaged head_dim=64 & 128 kernels (BF16 + FP16).

Covers UltraBERT (head_dim=128) plus SigLIP2 vision and Dasheng audio encoders (head_dim=64).
Reduces CUDA compilation from 53 `.cu` files to 5, cutting cold CI builds from ~30 min to ~4-5 min
and shrinking the release binary from ~350 MB to ~45 MB.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NEW_KERNEL_FILES = """const KERNEL_FILES: [&str; 5] = [
    "kernels/flash_api.cu",
    "kernels/flash_fwd_hdim64_fp16_sm80.cu",
    "kernels/flash_fwd_hdim64_bf16_sm80.cu",
    "kernels/flash_fwd_hdim128_fp16_sm80.cu",
    "kernels/flash_fwd_hdim128_bf16_sm80.cu",
];"""

NEW_RUN_MHA_FWD = """void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
  const bool valid_d = (params.d > 32 && params.d <= 64) || (params.d > 96 && params.d <= 128);
  if (params.block_table != nullptr || params.is_causal || !valid_d) {
    fprintf(
        stderr,
        "herb-serve slim flash-attn only supports unpaged non-causal head_dim=64 or 128 (got d=%u, causal=%d, paged=%d)\\n",
        params.d,
        params.is_causal ? 1 : 0,
        params.block_table != nullptr ? 1 : 0
    );
    std::abort();
  }
  FP16_SWITCH(!params.is_bf16, [&] {
      if (params.d <= 64) {
          run_mha_fwd_<elem_type, 64, false>(params, stream);
      } else {
          run_mha_fwd_<elem_type, 128, false>(params, stream);
      }
  });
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
    new_build_src, n_tp = re.subn(
        r"\.thread_percentage\(\s*0\.5\s*\)",
        ".thread_percentage(1.0)",
        new_build_src,
        count=1,
    )
    assert n_tp == 1, f"Failed to patch thread_percentage in {build_rs}"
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

    print(f"Trimmed candle-flash-attn in {root} to 5 hdim=64+128 non-causal .cu files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
