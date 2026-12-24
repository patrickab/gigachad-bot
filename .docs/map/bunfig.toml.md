# `bunfig.toml`

Makes bun install the workspace's packages into one flat node_modules folder at the repository root.

Provides:
- One hoisted node_modules shared by genai-host and packages/*

Facts:
- Other files count on that layout: run-genai-host.sh reads the installed Pi SDK's version from the root node_modules, and factory.yaml copies the root node_modules as a whole into worktrees and previews

## Directory

- [`.`](../module-map.md)
