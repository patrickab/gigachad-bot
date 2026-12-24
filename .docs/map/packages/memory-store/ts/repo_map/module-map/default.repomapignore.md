# `packages/memory-store/ts/repo_map/module-map/default.repomapignore`

Default list of files left out of every repository's map, such as lockfiles, generated code and images.

These files need no explanation and would cost every reader of a map a line. A repository adjusts the list with its own `.repomapignore`.

Provides:
- Ignore patterns in gitignore style, applied to every mapped repository

Invariants:
- It is read before the repository's own `.repomapignore`, so a `!pattern` there brings a file back; for a file in a folder excluded here, such as `generated/`, the pattern has to name the folder

Facts:
- Test files, submodules and the root's `.docs/` are left out by code, so a pattern here neither causes nor undoes that
- The import graph behind affected tests does not apply this list, since tests may reach code through fixtures or generated files
- A change here changes the map of every repository, not only this one

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)
