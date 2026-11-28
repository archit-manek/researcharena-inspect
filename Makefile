check:
	uv run ruff check
	uv run ruff format --check
	uv run basedpyright src tests
	uv run inspect-evals-lint --all
	$(MAKE) readmes READMES_FLAGS=--check
	uv run pre-commit run --all-files

test:
	uv run pytest

# The generator writes only src/<package>/README.md; the repo's one README is at the
# root, so a temporary symlink points the generator at it.
README_LINK := src/researcharena_inspect/README.md
readmes:
	ln -sfn ../../README.md $(README_LINK); \
	uv run inspect-evals-readmes generate $(READMES_FLAGS); status=$$?; \
	rm -f $(README_LINK); exit $$status

hooks:
	uv run pre-commit install

.PHONY: check test readmes hooks
