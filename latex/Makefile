TARGET = report

.PHONY: all clean

all: $(TARGET).pdf

$(TARGET).pdf: $(TARGET).tex literatura.bib
	pdflatex -interaction=nonstopmode -halt-on-error $(TARGET).tex
	bibtex $(TARGET)
	pdflatex -interaction=nonstopmode -halt-on-error $(TARGET).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TARGET).tex

clean:
	rm -f $(TARGET).aux $(TARGET).bbl $(TARGET).blg $(TARGET).log \
	      $(TARGET).out $(TARGET).toc $(TARGET).fls $(TARGET).fdb_latexmk \
	      $(TARGET).synctex.gz $(TARGET).bcf $(TARGET).run.xml
