# `packages/memory-store/ts/user_memory`

?

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`edit.ts`](user_memory/edit.ts.md)     | Every write of the user_memory plugin: batched topic edits, all-or-nothing per topic, under one writer lock. |
| [`index.ts`](user_memory/index.ts.md)   | Library entry of the user_memory plugin, published as `memory-store/user-memory` (package.json `exports`). |
| [`lines.ts`](user_memory/lines.ts.md)   | The one line format of every text the user_memory plugin answers agents (contract user-memory-text). |
| [`pages.ts`](user_memory/pages.ts.md)   | Markdown pages of user memory (contract user-memory-plugin, section Markdown pages): one page per topic, for a person… |
| [`prompt.ts`](user_memory/prompt.ts.md) | The memory rules and a thread's prompt block of the user_memory plugin (contracts user-memory-plugin and… |
| [`tools.ts`](user_memory/tools.ts.md)   | The user_memory plugin's four agent tools: definitions for MCP and one call entry (contracts user-memory-plugin and… |
| [`topics.ts`](user_memory/topics.ts.md) | Topics of the user_memory plugin: the entry's data types, its error, where topics live and the reads (contract… |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
- [`packages/memory-store/ts/log/`](log.md)
- [`packages/memory-store/ts/render/`](render.md)
- [`packages/memory-store/ts/store/`](store.md)
