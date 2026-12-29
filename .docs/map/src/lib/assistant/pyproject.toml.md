# `src/lib/assistant/pyproject.toml`

Declares the assistant library as a package of the Python workspace, with what it depends on.

Consumes:
- The workspace packages foundation, storage, content and model-access
- agent-sandbox, choreographer, plotly and pydantic

Provides:
- The dependency list of `lib.assistant`

Invariants:
- A dependency is declared here when this package imports it (checked by tests/test_package_manifests.py)

Facts:
- Which imports between packages are allowed stands in the root pyproject.toml, not here

## Directory

- [`src/lib/assistant/`](../assistant.md)
