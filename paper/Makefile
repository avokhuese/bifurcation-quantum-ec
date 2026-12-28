TECTONIC ?= $(HOME)/anaconda3/envs/tex/bin/tectonic

main.pdf: main.tex refs.bib $(wildcard ../results/figures/pdf/*.pdf)
	$(TECTONIC) --keep-logs main.tex

clean:
	rm -f main.pdf main.log main.aux main.bbl main.blg main.out
.PHONY: clean
