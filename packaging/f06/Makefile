PYTHON ?= python
VERSION = $(shell $(PYTHON) -c "import re; from pathlib import Path; print(re.search(r'^version = \"([^\"]+)\"', Path('pyproject.toml').read_text(), re.M)[1])")
WHEEL ?= dist/f06_p800-$(VERSION)-py3-none-any.whl

.PHONY: candidate release-check release
candidate:
	$(PYTHON) prepare.py
	$(PYTHON) -m build --no-isolation --wheel .

release-check:
	$(PYTHON) check_release.py "$(WHEEL)" --receipt "$(WHEEL).p800.json"

release: candidate
	$(MAKE) release-check
