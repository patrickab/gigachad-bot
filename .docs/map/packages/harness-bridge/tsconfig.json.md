# `packages/harness-bridge/tsconfig.json`

TypeScript settings for type-checking harness-bridge's source and tests.

Consumes:
- Bun's type definitions, the only ambient types loaded

Provides:
- Strict type checking of `src` and `test` together for the package's `types` script

Facts:
- It only checks and never emits: the package is used as TypeScript source
- Bundler module resolution is what lets the source import relative files without an extension

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
