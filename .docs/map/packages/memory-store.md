# `packages/memory-store`

Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings.

Agents and programs keep lasting knowledge here as plain files that they share without a server. Four things build on this file store: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each landing the agent factory makes on a repository's default branch changed; and the exploration, which collects the problems agents find in a repository and the verdicts judging agents give on them, and renders a report. The library also offers the queue for a limited number of slots on which the factory's work folders and the package `merge-queue` are built.

Agents work through the commands `memory-store` and `repo-map` or through tools a program offers them, programs through the library in `ts/`. All of them change the same files, so the library itself keeps concurrent writes apart with file locks and takes over a lock that a crashed process left. `repo-map` can also serve the repository map as a web page. The Linux desktop app in `apps/` puts a native window around that page, asks for the server's address and guards which pages the window may show.

## Boundaries

- Other packages can import only its six library entries: the store, the user memory, the changelog, the exploration, the repository map and the slot queue
- The commands and the library run under Bun straight from their TypeScript sources, without a build step: the map viewer bundles its browser code in memory when it runs, and only the desktop app is built beforehand

## Where to change

- Change how memory files are stored, locked or checked: `packages/memory-store/ts/lock.ts`, `packages/memory-store/ts/store`
- Change the repository map, its command or its web viewer: `packages/memory-store/ts/repo_map`
- Change what agents remember about the user and how they edit it: `packages/memory-store/ts/user_memory`
- Change how agents record and judge findings about a repository: `packages/memory-store/ts/exploration`
- Offer another command or library entry to other packages: `packages/memory-store/README.md`, `packages/memory-store/package.json`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`apps/`](memory-store/apps.md)                  | Holds the desktop application of the memory-store package: a Linux window for browsing repository maps. |
| [`ts/`](memory-store/ts.md)                      | Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it. |
| [`.gitignore`](memory-store/.gitignore.md)       | Keeps run output and installed dependencies of the memory-store package out of git. |
| [`README.md`](memory-store/README.md.md)         | Guide to memory-store, the file-based memory for agents: terms, command line, library and the plugins built on it. |
| [`package.json`](memory-store/package.json.md)   | Package manifest of memory-store: its two commands, six library entries, scripts and dependencies. |
| [`tsconfig.json`](memory-store/tsconfig.json.md) | Type-check settings for memory-store and the web page of its explorer app. |
