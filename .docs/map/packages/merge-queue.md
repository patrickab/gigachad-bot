# `packages/merge-queue`

Package that merges work into a git branch: merges take turns in a queue and can share one run of the checks.

It owns how merges into one branch take turns, share check runs and move the branch; what the checks are and what lands stay with its caller, so its README is read before changing either side (AGENTS.md).

## Boundaries

- Depends on `memory-store` of the workspace; its one public import is `merge-queue` (package.json)

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`src/`](merge-queue/src.md)                    | Lands a branch on a git target branch: merges take turns in a queue and can share one run of the checks. |
| [`README.md`](merge-queue/README.md.md)         | Documents how merges into one branch take turns, share check runs and move it, and what the caller must supply. |
| [`bunfig.toml`](merge-queue/bunfig.toml.md)     | Makes the merge-queue package's `bun test` runs use a temp folder of their own, removed with the run. |
| [`package.json`](merge-queue/package.json.md)   | Package manifest of merge-queue: its single public entry, check scripts and its dependency on memory-store. |
| [`tsconfig.json`](merge-queue/tsconfig.json.md) | TypeScript type-check settings of the merge-queue package. |
