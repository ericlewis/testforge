SHELL := /bin/bash
JOBNAME := main
TEX := pdflatex -interaction=nonstopmode -halt-on-error
BIB := bibtex

.PHONY: all pdf clean distclean

all: pdf

pdf: $(JOBNAME).pdf

$(JOBNAME).pdf: $(JOBNAME).tex refs.bib sections/*.tex
	$(TEX) $(JOBNAME).tex
	$(BIB) $(JOBNAME)
	$(TEX) $(JOBNAME).tex
	$(TEX) $(JOBNAME).tex

clean:
	rm -f $(JOBNAME).aux $(JOBNAME).bbl $(JOBNAME).blg $(JOBNAME).log $(JOBNAME).out $(JOBNAME).toc

distclean: clean
	rm -f $(JOBNAME).pdf
