# `package.json`

Joins the agent definitions, genai-host, packages/, perf and the diagram service src/c4 into one bun workspace.

It lets genai-host and the packages import the repository's own packages directly instead of published versions. The agent definitions under `agents/` are a member so that the agent factory can depend on them and its release holds them. The web frontend is not part of the workspace and has its own npm install.

Provides:
- One bun.lock and one node_modules at the repository root for all workspace members

Invariants:
- `overrides` count only here, not in a member: `lodash-es` is held at 4.18.1 for the diagram service

Facts:
- `bun install` is run at the repository root, not in a member's folder
- A new folder under packages/ joins the workspace by the glob, so the lockfile changes with it
- A factory release holds the workspace members named here

## Directory

- [`.`](../module-map.md)
