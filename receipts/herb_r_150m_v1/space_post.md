# Discussion Title
Herb-R 150M (v1, 157.55M recurrent encoder) submission — decision-index PR #653

# Discussion Body
Hi! Submitting **Herb-R 150M (`ericlewis/herb-r-150m` @ `d613fadaf50c4d598cf3167a6d1afd9020810023`, Apache-2.0)** — a 157.55M-parameter bidirectional encoder decision model (`HerbFoundation` / UltraBERT 24L x 768H + `T=2` recurrent candidate-conditioned evidence refinement `HerbRRecurrentHead`, `0` generated tokens, RTX 5090 CUDA-graph `p50 = 2.45 ms`) — for Decision Index 0.4 private evaluation.

- **GitHub submission PR:** https://github.com/apolinario/decision-index/pull/653
- **Model weights & standalone code (public, pinned, Apache-2.0):** https://huggingface.co/ericlewis/herb-r-150m/tree/d613fadaf50c4d598cf3167a6d1afd9020810023
- **Complete 0.3 public results dataset (ungated):** https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/56e6e4eebe61aeeda218bf77c968390c855a345d/runs/herb-r-150m-v1 (`complete: true`; run totals: `140,603 ok`, `17 unsupported`, `0 errors` across `140,620` total requests; `140,178` post-exclusion scored-suite requests; public 0.3 index **49.17**, raw `62.21`, breadth `46.13`)
- **Inference for private run:** Self-contained `modeling_herb_r.py` + `submissions/herb-r-150m/herb_r_engine.py:HerbREngine` with zero external repo dependencies (`max_seq_len=32768`, `on_overflow="error"`, bundled zero-bias `calib.json`).

Happy to help with any setup or runtime questions!
