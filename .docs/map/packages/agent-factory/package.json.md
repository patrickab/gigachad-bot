# `packages/agent-factory/package.json`

Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies.
Entry: The agent factory package: its command, library exports and Pi extension

It connects the factory to those who use it: a command line program, a library for other packages, and an extension that the Pi coding agent loads. Its scripts are also how a release is promoted or rolled back.

Consumes:
- The sibling workspace packages `agent-definitions` (the repository's `agents/` folder), `harness-bridge`, `machine-settings`, `memory-store` and `merge-queue`
- The Pi packages under `@earendil-works`, at any version

Provides:
- The `factory` command
- Importable entries for the core, the published answer types, the sample answers and the detail texts
- The extension that Pi loads when this package is installed into it
- The release scripts: promote, rollback and status
- The type check that the repository's check pipeline (`factory/gates.sh`) runs

Invariants:
- An import by package name reaches the four listed exports and nothing else; genai-host and the Python backend call the `factory` command, and `redeploy.sh` and `scripts/sync-factory-answers.sh` use files of `src/` by path
- The `scenarios` script runs with the same `bun test` options as the release check (`passesScenarios` in `src/release.ts`), so a run by hand shows what the release check would

Facts:
- `bun run test` runs plain `bun test` with the end-to-end scenarios; `factory/gates.sh packages/agent-factory:test` leaves them out

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
