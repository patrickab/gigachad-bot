# `tsconfig.json`

TypeScript compiler settings used only for type checking the Bun sources and the desktop app's page code.

Provides:
- Strict, noEmit checking of `ts/**/*.ts`, `scripts/**/*.ts` and `app/page/**/*.ts` with Bun types and `.ts` import extensions allowed

Facts:
- Excludes `ts/analysis/languages/fixtures/**` and `ts/analysis/fixtures/**` (test-only parse worker entries)

## Directory

- [`.`](../module-map.md)
