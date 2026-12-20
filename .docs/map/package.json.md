# `package.json`

Package manifest of the private memory-store Bun package: bin, library export and scripts.

Declares the ESM package `memory-store`, with the CLI bin pointing at ts/cli/main.ts and the library export at ts/index.ts. Scripts run Bun tests and the TypeScript check; dev dependencies are Bun types and TypeScript.

Consumes:
- ts/cli/main.ts
- ts/index.ts

Provides:
- bin `memory-store` -> ts/cli/main.ts
- export `.` -> ts/index.ts
- scripts: test (bun test), types (tsc --noEmit)

Facts:
- Private, type: module; no runtime dependencies
- Dependents import it by git commit pinned in their lockfile

## Directory

- [`.`](../module-map.md)
