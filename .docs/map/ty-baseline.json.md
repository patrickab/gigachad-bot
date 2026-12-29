# `ty-baseline.json`

Lists the known Python type errors that the type check tolerates, so that only new ones fail.

It lets the code be type checked although src/backend and src/lib still hold errors. Each entry stands under its file's path with the rule, the columns and the number of lines, without a line number or message.

Consumes:
- ty, which writes it with `ty check --update-baseline`

Provides:
- The baseline pyproject.toml names under `[tool.ty]`

Invariants:
- It is written by ty, never by hand (pyproject.toml)
- It only shrinks: a new type error is fixed instead of added (pyproject.toml, AGENTS.md)

## Directory

- [`.`](../module-map.md)
