# `db/schema/0003_sandbox_asset_kind.sql`

Allows files produced by the code sandbox to be stored as assets.

Consumes:
- The kind constraint of the assets table

Provides:
- The asset kind `sandbox`, used by the sandbox service

Facts:
- It restates the full list of asset kinds: a further kind has to repeat all of them

## Directory

- [`db/schema/`](../schema.md)
