# `packages/harness-bridge/tsconfig.json`

TypeScript settings for type-checking harness-bridge's source and tests.

Consumes:
- Bun's type definitions, the one type package its `types` setting names

Provides:
- Strict type checking of `src` and `test` together for the package's `types` script

State:
- The last check's result in the root's `node_modules/.cache/harness-bridge.tsbuildinfo`, from which the next check starts

Facts:
- It only checks and emits no JavaScript: the package is used as TypeScript source
- Bundler module resolution is what lets the source import relative files without an extension

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
