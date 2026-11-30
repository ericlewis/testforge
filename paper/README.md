# Herb-150M arXiv Manuscript (`paper/`)

LaTeX source for **Good Judgment on a Small Budget: Bounded-Rationality Typed Decision Encoders at 3 Milliseconds** (`ericlewis/herb-150m`). All numerical macros, tables, and empirical figures in `generated/` and `figures/` are built automatically from verified `runs/**/scores.json` receipts.

## Regenerating Tables & Figures

From `/Users/ericlewis/Developer/testforge/paper`:

```bash
uv run --no-sync --with matplotlib python3 -W error build_assets.py
```

## Compiling PDF & Building arXiv Source Tarball

```bash
# Regenerate assets and compile main.pdf via tectonic/latexmk/pdflatex:
make pdf

# Build clean arXiv submission archive (paper/herb150m_arxiv.tar.gz) & verify standalone compilation:
make arxiv-test
```
