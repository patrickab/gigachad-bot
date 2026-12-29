# `packages/machine-settings/package.json`

Manifest of the machine-settings package: what others may import from it and how it is type-checked and tested.

Consumes:
- TypeScript 7 by its path in the root `node_modules` for the `types` script
- `bun test` for the `test` script

Provides:
- Three import paths: `machine-settings` (the settings), `machine-settings/browser-scope` and `machine-settings/test-run-folder`

Facts:
- It declares development dependencies only, no runtime ones
- The `typescript` 5.9 development dependency is not what `types` runs

## Directory

- [`packages/machine-settings/`](../machine-settings.md)
