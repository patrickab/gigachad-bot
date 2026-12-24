# `packages/memory-store/ts`

Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it.

Agents and commands share these files without a server, so the library itself has to keep concurrent writes apart and refuse unsafe paths. It has a general core and four plugins: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each merge into a repository changed; and the exploration, in which agents record and judge the problems they find in a repository and from which a report is rendered.

In the core, `store/` keeps memories as files that are changed in place, while `log/` keeps append-only histories from which the current state is replayed. Writes run under the file locks of `lock.ts`, which take over a lock left by a crashed process; reading a store takes no lock. The plugins reach the core through `plugin-kit.ts`. The command in `cli/` works on the store and hands calls of `exploration` over to that plugin. `render/` gives the repository map and the user memory the same way of keeping generated pages in line with their source, while the changelog only adds to its file and never rebuilds it.

## Boundaries

- The plugins import the core only through `plugin-kit.ts`; a test fails on any import around it
- The main entry exports nothing of the plugins; each plugin has its own package entry
- File locks rely on Linux `/proc`, so the library works on Linux only

## Where to change

- Offer something new to packages that import `memory-store`: `packages/memory-store/ts/index.ts`
- Let a plugin use another part of the core: `packages/memory-store/ts/plugin-kit.ts`
- Fix writers that block each other or a lock that is never released: `packages/memory-store/ts/lock.ts`
- Add a failure code callers can react to: `packages/memory-store/ts/util.ts`

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`changelog/`](ts/changelog.md)        | Changelog library: records what each merge into a repository changed, as a log and as a markdown file. |
| [`cli/`](ts/cli.md)                    | The `memory-store` command line tool, with which agents create, list, read and change their file-based memory. |
| [`exploration/`](ts/exploration.md)    | Lets many agents record and judge problems they find in a repository, and renders the findings as a Markdown report. |
| [`log/`](ts/log.md)                    | Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state. |
| [`render/`](ts/render.md)              | Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync. |
| [`repo_map/`](ts/repo_map.md)          | The repository map: describes what each file and directory of a repository is for, as a library, command and viewer. |
| [`store/`](ts/store.md)                | Library that keeps agents' memories as files on disk: finds, checks, reads and changes them safely. |
| [`user_memory/`](ts/user_memory.md)    | Long-term memory about the user: a tree of topics with lasting facts that agents read and edit through tools. |
| [`index.ts`](ts/index.ts.md)           | Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks. |
| [`lock.ts`](ts/lock.ts.md)             | File locks that let only one process at a time write to a memory store or log. |
| [`plugin-kit.ts`](ts/plugin-kit.ts.md) | The only door through which the repository map, user memory, changelog and exploration may use the memory-store core. |
| [`util.ts`](ts/util.ts.md)             | Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes. |

## Entry points

- [`packages/memory-store/ts/index.ts`](ts/index.ts.md) — The memory-store library, imported as `memory-store`
