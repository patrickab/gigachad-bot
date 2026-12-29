# `skills/analyze-factory/sections/tools.md`

Part of the factory analysis skill on how many tool calls agents make, their size and their failures.

Consumes:
- The `agents` frame of `frames.py`, `factory insights` and `factory plans.report`

Provides:
- Queries for calls, result tokens and failures per role and tool, with dated baselines and source files

Facts:
- A bash command that exits non-zero is a result, not a failure
- Compare tokens per agent: shares hide size
- The user had the shell guard removed; the file says not to bring it back

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
