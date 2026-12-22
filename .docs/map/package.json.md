# `package.json`

Package manifest of the private memory-store Bun package: bin, library exports and scripts.

Declares the ESM package `memory-store`, with the CLI bin pointing at ts/cli/main.ts, the library export at ts/index.ts and the subpath `memory-store/user-memory` at ts/user_memory/index.ts. Scripts run Bun tests and the TypeScript check; dev dependencies are Bun types and TypeScript.

Consumes:
- ts/cli/main.ts
- ts/index.ts
- ts/user_memory/index.ts

Provides:
- bin `memory-store` -> ts/cli/main.ts
- export `.` -> ts/index.ts
- export `./user-memory` -> ts/user_memory/index.ts (gigachad-bot's import, checked by ts/user_memory/index.test.ts)
- scripts: test (bun test), types (tsc --noEmit)

Facts:
- Private, type: module; no runtime dependencies
- Dependents import it by git commit pinned in their lockfile

## Directory

- [`.`](../module-map.md)
