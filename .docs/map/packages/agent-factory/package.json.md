# `packages/agent-factory/package.json`

Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies.
Entry: The agent factory package: its command, library exports and Pi extension

It connects the factory to those who use it: a command line program, a library for other packages, and an extension that the Pi coding agent loads. Its scripts are also how a release is promoted or rolled back and how the package is checked.

Consumes:
- The sibling workspace packages `harness-bridge` and `memory-store`
- The Pi packages under `@earendil-works`, at any version

Provides:
- The `factory` command
- Importable entries for the core, the published answer types and the sample answers
- The extension that Pi loads when this package is installed into it
- The release scripts: promote, rollback and status
- The package's own gate: the type check, then the package's test script over all tests

Invariants:
- Other packages reach the factory only through the three listed exports

Facts:
- The repository's check pipeline runs `gates` in place of `types` and `test` because this script exists: removing or renaming it changes how the package is checked
- `bun run test` runs plain `bun test`, not the changed-tests script the gate uses, so it does not leave out the scenarios

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
