# `bunfig.toml`

Rules for bun installs of the workspace, and the test preload of a bun test run started at the root.

Consumes:
- The test-run-folder preload of packages/machine-settings, loaded by `bun test` started at the root

Provides:
- One hoisted node_modules shared by genai-host, packages/* and src/c4
- No package's install script runs, bun's own list of trusted packages included
- No version younger than 7 days is resolved, except where a command sets another age: run-genai-host.sh does for the Pi SDK
- A temp folder of its own for a `bun test` run started at the root

Facts:
- Other files count on that layout: run-genai-host.sh reads the installed Pi SDK's version from the root node_modules, and factory.yaml copies the root node_modules as a whole into worktrees and previews
- The release age is checked when a version is resolved: `bun install --frozen-lockfile` installs a younger one that bun.lock names
- Each folder with bun tests has a bunfig.toml with its own `[test]` preload: a run there does not take this one
- A factory release holds this file, so its preload must lie inside the release's paths (checked by packages/agent-factory/src/release.test.ts)

## Directory

- [`.`](../module-map.md)
