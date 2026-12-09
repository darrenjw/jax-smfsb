# Makefile

SOURCE=$(wildcard *.py)

TARGETS=$(patsubst %.py,%.txt,$(SOURCE))

FORCE:
	make $(TARGETS)


%.txt: %.py
	uv run --group demos python $< > $@

edit:
	emacs Makefile *.py &

clean:
	rm -f *.txt *.pdf


# eof

