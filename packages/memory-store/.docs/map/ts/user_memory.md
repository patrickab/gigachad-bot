# `ts/user_memory`

The user_memory plugin: a user's memory kept as a tree of topics, each topic an append-only log of facts.

Topics live in the memory_store `user` of the memory-store root, one log per topic, so every change keeps who made it and why. topics.ts owns the file layout and the lock-free reads; edit.ts is the only writer. Agents reach memory through text: tools.ts offers the four agent tools and prompt.ts the rules and a thread's prompt block, both formatting every answer through the one line format of lines.ts. pages.ts renders the topics as markdown pages for a person to read, built from the reads only, and syncs them into a folder on call. index.ts is the package's `memory-store/user-memory` entry that gigachad-bot imports; the root entry exports none of this.

## Boundaries

- No module outside topics.ts and edit.ts reads or writes topic files
- Agent-facing text is formatted only through lines.ts; tools and prompt hold no memory logic
- Consumers import only through index.ts (`memory-store/user-memory`); it re-exports the entry of contract user-memory-plugin plus the types UserMemoryToolContext and SyncResult

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`edit.ts`](user_memory/edit.ts.md)     | Every write of the user_memory plugin: `editTopics` (contracts user-memory-plugin and user-memory-storage). |
| [`index.ts`](user_memory/index.ts.md)   | Library entry of the user_memory plugin, published as `memory-store/user-memory` (package.json `exports`). |
| [`lines.ts`](user_memory/lines.ts.md)   | The one line format of every text the user_memory plugin answers agents (contract user-memory-text). |
| [`pages.ts`](user_memory/pages.ts.md)   | Markdown pages of user memory (contract user-memory-plugin, section Markdown pages): one page per topic, for a person… |
| [`prompt.ts`](user_memory/prompt.ts.md) | The memory rules and a thread's prompt block of the user_memory plugin (contracts user-memory-plugin and… |
| [`tools.ts`](user_memory/tools.ts.md)   | The user_memory plugin's four agent tools: definitions for MCP and one call entry (contracts user-memory-plugin and… |
| [`topics.ts`](user_memory/topics.ts.md) | Topics of the user_memory plugin: the entry's data types, its error, where topics live and the reads (contract… |

## Imports from

- [`ts/`](../ts.md)
- [`ts/log/`](log.md)
- [`ts/render/`](render.md)
- [`ts/store/`](store.md)
