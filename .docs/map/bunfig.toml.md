# `bunfig.toml`

Rules for bun installs of the workspace: one flat node_modules at the root, no install scripts, a 7-day release age.

Provides:
- One hoisted node_modules shared by genai-host, packages/* and src/c4
- No package's install script runs, bun's own list of trusted packages included
- No version younger than 7 days is resolved, except where a command sets another age: run-genai-host.sh does for the Pi SDK

Facts:
- Other files count on that layout: run-genai-host.sh reads the installed Pi SDK's version from the root node_modules, and factory.yaml copies the root node_modules as a whole into worktrees and previews
- The release age is checked when a version is resolved: `bun install --frozen-lockfile` installs a younger one that bun.lock names

## Directory

- [`.`](../module-map.md)
