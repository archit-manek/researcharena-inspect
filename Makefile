check:
	uv run ruff check
	uv run ruff format --check
	uv run basedpyright src tests
	uv run inspect-evals-lint --all
	$(MAKE) readmes READMES_FLAGS=--check
	uv run pre-commit run --all-files

test:
	uv run pytest

# The generator writes only src/<package>/README.md, and only the sections whose tags
# it finds there. A temporary symlink points it first at the root README (Contributors,
# Options), then at docs/PARAMETERS.md (the full parameter list).
README_LINK := src/researcharena_inspect/README.md
readmes:
	status=0; for target in ../../README.md ../../docs/PARAMETERS.md; do \
		ln -sfn $$target $(README_LINK); \
		uv run inspect-evals-readmes generate $(READMES_FLAGS) || status=$$?; \
	done; rm -f $(README_LINK); exit $$status

hooks:
	uv run pre-commit install

.PHONY: check test readmes hooks
