# Makefile

VERSION=$(shell uv version --short)

.PHONY: FORCE sync lock build test publish docs demos format check commit edit todo

FORCE:
	make sync
	make test

sync:
	uv sync

lock:
	uv lock

build:
	rm -rf dist
	uv build

test:
	uv run pytest tests/

publish:
	make build
	uv publish dist/*$(VERSION)*

docs:
	uv run --group docs make -C docs html

demos:
	make -C demos

format:
	uv run black .

check:
	uv run ruff check --select N
	uv run ruff check

commit:
	make format
	uv run ruff check --select N
	make test
	git commit -a
	git push
	git pull
	git log|less

edit:
	emacs Makefile *.toml *.md src/jsmfsb/*.py demos/*.py tests/*.py &

todo:
	grep TODO: demos/*.py src/jsmfsb/*.py tests/*.py



# eof
