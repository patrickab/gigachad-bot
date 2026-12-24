# `package.json`

Joins genai-host and everything under packages/ into one bun workspace with a shared lockfile.

It lets genai-host import the repository's own packages directly instead of published versions. The web frontend is not part of the workspace and has its own npm install.

Provides:
- One bun.lock and one node_modules at the repository root for all workspace members

Facts:
- `bun install` is run at the repository root, not in a member's folder
- A new folder under packages/ joins the workspace by the glob, so the lockfile changes with it

## Directory

- [`.`](../module-map.md)
