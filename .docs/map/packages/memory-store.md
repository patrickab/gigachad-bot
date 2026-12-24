# `packages/memory-store`

Package for what agents remember: file-based memory, the repository map and long-term memory about the user.

Agents and programs keep lasting knowledge here as plain files that they share without a server. Three things build on this file store: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; and the changelog, which records what each merge into a repository changed.

Agents work through the commands `memory-store` and `repo-map`, programs through the library in `ts/`; both change the same files, so the library itself keeps concurrent writes apart with file locks. `repo-map` can also serve the repository map as a web page. The Linux desktop app in `apps/` only puts a native window around that page and asks for the server's address.

## Boundaries

- Other packages can import only its four library entries: the store, the user memory, the changelog and the repository map
- The code runs under Bun straight from its TypeScript sources; there is no build step

## Where to change

- Change how memory files are stored, locked or checked: `packages/memory-store/ts/lock.ts`, `packages/memory-store/ts/store`
- Change the repository map, its command or its web viewer: `packages/memory-store/ts/repo_map`
- Change what agents remember about the user and how they edit it: `packages/memory-store/ts/user_memory`
- Offer another command or library entry to other packages: `packages/memory-store/README.md`, `packages/memory-store/package.json`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`apps/`](memory-store/apps.md)                  | Holds the desktop application of the memory-store package: a Linux window for browsing repository maps. |
| [`ts/`](memory-store/ts.md)                      | Stores agents' memory as plain files, and builds the repository map, user memory and merge changelog on top of it. |
| [`.gitignore`](memory-store/.gitignore.md)       | Keeps run output and installed dependencies of the memory-store package out of git. |
| [`README.md`](memory-store/README.md.md)         | Guide to memory-store, the file-based memory for agents: terms, command line, library, changelog and user memory. |
| [`package.json`](memory-store/package.json.md)   | Package manifest of memory-store: its two commands, four library entries, scripts and dependencies. |
| [`tsconfig.json`](memory-store/tsconfig.json.md) | Type-check settings for memory-store and the web page of its explorer app. |
