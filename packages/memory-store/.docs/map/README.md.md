# `README.md`

User guide of memory-store: terms, install, CLI, library API, user memory, error codes and a suggested agent prompt.

Explains the file-based memory for agents (JSON fact memories, markdown documents, JSON-lines logs in a root folder) and how to use it through the `memory-store` CLI or as a Bun/TypeScript library. It is the only prose reference for CLI commands, op fields, exit codes and the exported library surface, including the log primitive, the tree renderer, page sync, lock helpers and the `memory-store/user-memory` entry.

Consumes:
- ts/cli/main.ts behavior
- ts/index.ts exports
- ts/user_memory/index.ts exports and the user_memory file layout and line format

Provides:
- Glossary: root, memory_store, declared directory, memory, fact, document, log
- CLI usage, ops table and exit codes 0/1/2
- Library export list by area (store, log primitive, rendering and syncing, locks and files), including what a Log read accepts and the change kinds appendWith takes
- User memory section: where topics live in files, the entry's functions, the four agent tools with the line format, pages rendered on call
- Suggested system prompt for agents

Invariants:
- Root resolution order: --root, MEMORY_STORE_ROOT, ~/.pi/memory_store; the real root is refused when NODE_ENV=test
- retire deletes the fact; legacy retired facts are ignored and dropped on next write
- The Log line states the strict-read rule and the appendWith batch rule (add, edit, remove, purge, event; purge rewrites the file atomically) of ts/log/records.ts and must change with them
- The Rendering and syncing entries state the contracts of ts/render/tree.ts and ts/render/sync.ts and must change with them
- The User memory section states contracts user-memory-plugin, user-memory-storage and user-memory-text and must change with them

Facts:
- README says the library surface includes the Role tool; both the CLI and library mention `invalid_json` only as a CLI code

## Directory

- [`.`](../module-map.md)
