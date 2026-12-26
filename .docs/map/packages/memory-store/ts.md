# `packages/memory-store/ts`

Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it.

Agents and commands share these files without a server, so the library itself has to keep concurrent writes apart and refuse unsafe paths. It has a general core and four plugins: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each landing on a repository's default branch changed; and the exploration, which collects the problems agents find in a repository and what became of them.

In the core, `store/` keeps memories as files that are changed in place, while `log/` keeps histories that edits append to and from which the current state is replayed. Edits to both run under the file locks of `lock.ts`, which take over a lock left by a crashed process; reading a store takes no lock. `slot-pool.ts` builds on the same locks a queue for a limited number of slots, which the agent factory imports for its work folders and merge queues. The plugins reach the core through `plugin-kit.ts` and all four keep their records in logs. The command in `cli/` works on the store and hands calls of `exploration` over to that plugin. `render/` prints path trees for the repository map and the user memory, and keeps a folder of generated pages in line with their source.

## Boundaries

- The plugins' source imports the core only through `plugin-kit.ts`; a test fails on a relative import around it, but does not check the plugins' own test files
- The main entry exports nothing of the plugins; each of the four has a package entry of its own
- File locks rely on Linux `/proc`, so they work on Linux only

## Where to change

- Offer something new to packages that import `memory-store`: `packages/memory-store/ts/index.ts`
- Let a plugin use another part of the core: `packages/memory-store/ts/plugin-kit.ts`
- Fix writers that block each other or a lock that is never released: `packages/memory-store/ts/lock.ts`
- Change the queue order or how waiting works for work folders and merges: `packages/memory-store/ts/slot-pool.ts`
- Add a failure code callers can react to: `packages/memory-store/ts/util.ts`

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`changelog/`](ts/changelog.md)        | Changelog library: records what landed on a repository's default branch, as a log and as a markdown file. |
| [`cli/`](ts/cli.md)                    | The `memory-store` command line tool, with which agents create, list, read and change their file-based memory. |
| [`exploration/`](ts/exploration.md)    | Lets many agents record, check and explain problems they find in a repository, and shows them as a report or a panel. |
| [`log/`](ts/log.md)                    | Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state. |
| [`render/`](ts/render.md)              | Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync. |
| [`repo_map/`](ts/repo_map.md)          | The repository map: describes what each file and directory of a repository is for, as a library, command and viewer. |
| [`store/`](ts/store.md)                | Library that keeps agents' memories as files on disk: finds, checks, reads and changes them safely. |
| [`user_memory/`](ts/user_memory.md)    | Long-term memory about the user: a tree of topics with lasting facts that agents read and edit through tools. |
| [`index.ts`](ts/index.ts.md)           | Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks. |
| [`lock.ts`](ts/lock.ts.md)             | File locks that let only one process at a time write to a memory store or log. |
| [`plugin-kit.ts`](ts/plugin-kit.ts.md) | The only door through which the repository map, user memory, changelog and exploration may use the memory-store core. |
| [`slot-pool.ts`](ts/slot-pool.ts.md)   | The one slot queue (`memory-store/slot-pool`): the factory's pi-slots and reading folders and the merge queues are… |
| [`util.ts`](ts/util.ts.md)             | Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes. |

## Entry points

- [`packages/memory-store/ts/index.ts`](ts/index.ts.md) — The memory-store library, imported as `memory-store`
