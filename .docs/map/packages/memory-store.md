# `packages/memory-store`

Package for what agents remember: file-based memory, the repository map and long-term memory about the user.

Agents and programs keep lasting knowledge here as plain files, without a server. On this base stand the repository map, which describes what each file and directory of a repository is for, and the user memory, which holds lasting facts about the user. The package offers two commands, `memory-store` and `repo-map`, and a library; a small Linux desktop app shows the map viewer in a window of its own.

## Boundaries

- Other packages can import only its three library entries: the store, the user memory and the repository map

## Where to change

- Change how memory files are stored, locked or checked: `packages/memory-store/ts/lock.ts`, `packages/memory-store/ts/store`
- Change the repository map, its commands or its viewer: `packages/memory-store/ts/repo_map`
- Change what agents remember about the user and how they edit it: `packages/memory-store/ts/user_memory`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`apps/`](memory-store/apps.md)                  | Holds the desktop application of the memory-store package: a Linux window for browsing repository maps. |
| [`ts/`](memory-store/ts.md)                      | Stores what agents should remember as plain files, and builds the repository map and the user memory on top of that. |
| [`.gitignore`](memory-store/.gitignore.md)       | Keeps run output and installed dependencies of the memory-store package out of git. |
| [`README.md`](memory-store/README.md.md)         | Guide to memory-store, the file-based memory for agents: terms, command line, library and user memory. |
| [`package.json`](memory-store/package.json.md)   | Package manifest of memory-store: its two commands, three library entries, scripts and dependencies. |
| [`tsconfig.json`](memory-store/tsconfig.json.md) | Type-check settings for memory-store and the web page of its explorer app. |
