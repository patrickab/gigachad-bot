# `tsconfig.json`

TypeScript configuration for type checking only, in strict mode with Bun types.

Checks ts/**/*.ts and scripts/**/*.ts with strict settings, bundler module resolution and .ts import extensions allowed. Nothing is emitted; Bun runs the sources directly.

Consumes:
- Bun type definitions (@types/bun)

Provides:
- Compiler options used by `bun run types`

Facts:
- include lists scripts/**/*.ts although no scripts directory is in this pack

## Directory

- [`.`](../module-map.md)
