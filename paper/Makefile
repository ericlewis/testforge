.PHONY: assets pdf arxiv-tar arxiv-test clean

ARXIV_TAR := herb150m_arxiv.tar.gz

assets:
	uv run --no-sync --with matplotlib python3 -W error build_assets.py

pdf: assets
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex; \
	else \
		echo "No TeX engine (tectonic/latexmk/pdflatex) found on PATH. Assets in generated/ and figures/ are ready for Overleaf or arXiv upload."; \
		exit 1; \
	fi

arxiv-tar: assets
	rm -f $(ARXIV_TAR) main.aux main.bbl main.blg main.log main.out main.toc
	tectonic -X compile --keep-intermediates main.tex
	test -s main.bbl
	COPYFILE_DISABLE=1 tar -czf $(ARXIV_TAR) \
		main.tex \
		main.bbl \
		refs.bib \
		sections/*.tex \
		generated/*.tex \
		figures/*.pdf \
		figures/fig_architecture.tex
	rm -f main.aux main.bbl main.blg main.log main.out main.toc
	@echo "Built clean arXiv source archive: $(ARXIV_TAR)"

arxiv-test: arxiv-tar
	@tmpdir=$$(mktemp -d /tmp/herb_arxiv_test.XXXXXX) && \
	tar -xzf $(ARXIV_TAR) -C "$$tmpdir" && \
	(cd "$$tmpdir" && tectonic -X compile main.tex) && \
	rm -rf "$$tmpdir" && \
	echo "Verified self-contained arXiv archive compiles cleanly."

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.pdf $(ARXIV_TAR)
