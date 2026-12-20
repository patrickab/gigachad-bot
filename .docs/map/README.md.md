# `README.md`

User guide of memory-store: terms, install, CLI, library API, error codes and a suggested agent prompt.

Explains the file-based memory for agents (JSON fact memories, markdown documents, JSON-lines logs in a root folder) and how to use it through the `memory-store` CLI or as a Bun/TypeScript library. It is the only prose reference for CLI commands, op fields, exit codes and the exported library surface, including the log primitive and lock helpers.

Consumes:
- ts/cli/main.ts behavior
- ts/index.ts exports

Provides:
- Glossary: root, memory_store, declared directory, memory, fact, document, log
- CLI usage, ops table and exit codes 0/1/2
- Library export list by area (store, log primitive, locks and files)
- Suggested system prompt for agents

Invariants:
- Root resolution order: --root, MEMORY_STORE_ROOT, ~/.pi/memory_store; the real root is refused when NODE_ENV=test
- retire deletes the fact; legacy retired facts are ignored and dropped on next write

Facts:
- README says the library surface includes the Role tool; both the CLI and library mention `invalid_json` only as a CLI code

## Directory

- [`.`](../module-map.md)
