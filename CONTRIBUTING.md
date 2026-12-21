# Contributing to numpy-stl

Contributions are welcome! This guide covers the modern development
workflow.

<!-- ppt-begin: reporting -->
## Reporting bugs

Search the [existing issues](https://github.com/wolph/numpy-stl/issues) first, then open
a [new issue](https://github.com/wolph/numpy-stl/issues/new/choose) with the bug report
form. It asks for a reproduction, the real output and your versions, because
those are needed to find the cause.

Report a vulnerability privately instead, as described in
[SECURITY.md](https://github.com/wolph/numpy-stl/blob/develop/SECURITY.md).
<!-- ppt-end: reporting -->

If applicable, include the STL file that triggers the issue in your bug
report.

## Setting up

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [lefthook](https://github.com/evilmartians/lefthook) (git hooks)

### Quick Start

1. Clone and install:

   ```bash
   git clone https://github.com/WoLpH/numpy-stl.git
   cd numpy-stl
   uv sync --all-extras
   ```

2. Install git hooks:

   ```bash
   lefthook install
   ```

### Pre-commit Hooks

Lefthook runs these checks in parallel on every commit:

- `ruff check` -- linting
- `ruff format` -- code formatting (auto-fixes staged)
- `ty check` -- type checking

If a hook fails, fix the issue and re-commit.

## Running the tests

```bash
uv run pytest
```

This runs all tests with coverage reporting and doctest validation.

To run a subset:

```bash
uv run pytest tests/test_mesh.py -x
```

pytest doesn't run the linter or the type checkers. Run those with:

```bash
uv run tox -e lint
uv run tox -e pyrefly,mypy,basedpyright,ty
```

Before you open a pull request, run everything CI runs:

```bash
uv run tox
```

That covers Python 3.10 to 3.13 with numpy 1 and 2, a run with the
`speedups` package, the linter, the type checkers, the documentation build,
the examples in the documentation and the combined coverage, which has to
be 100%.

## Code Style

- **Formatter**: ruff (79-character line length)
- **Quotes**: single quotes for all strings, including docstrings
- **Docstrings**: Google-style (`Args:`, `Returns:`, `Raises:`)
- **Type hints**: required on all functions and methods

## Building Documentation

```bash
cd docs
uv run sphinx-build -b html . _build/html
```

Open `docs/_build/html/index.html` to preview.

<!-- ppt-begin: formatting -->
## Automatic formatting

You don't have to spend time on formatting. On a pull request the autofix.ci
app applies the fixes Ruff can make and commits them to your branch, also when
you work from a fork. What Ruff can't fix still fails the lint check and needs
your attention.

Apply the same fixes locally with:

```console
uvx --with tox-uv tox -e ruff-fix
```
<!-- ppt-end: formatting -->

<!-- ppt-begin: ai-use -->
## AI use

You can use AI tools, as long as you have read and understood every change you
submit and answer review questions yourself. Say in one sentence which tool you
used, what it did and what you checked. Pull requests and issues that an agent
submits on its own aren't accepted.

The full text is in
[AI_POLICY.md](https://github.com/wolph/numpy-stl/blob/develop/AI_POLICY.md).
<!-- ppt-end: ai-use -->

<!-- ppt-begin: pull-requests -->
## Pull requests

1. Create your branch from `develop` and open the pull request against
   `develop`.
2. Keep it to one change. For a new feature or a change in behaviour, open an
   issue first so the design can be discussed before you write the code.
3. Add tests, and update the documentation if the behaviour changes. A bug fix
   comes with a test that fails without the fix.
4. Run the tests locally and list the commands in the pull request.

If a question about your pull request stays open for 14 days, it closes
automatically. Leave a comment when you have time to continue, and it can be
reopened.
<!-- ppt-end: pull-requests -->

All CI checks must pass (tests, lint, type checking). The PR should work for
Python 3.10, 3.11, 3.12, and 3.13.
