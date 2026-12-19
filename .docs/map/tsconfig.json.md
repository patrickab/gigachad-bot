# `tsconfig.json`

TypeScript compiler settings used only for type checking the Bun sources.

Provides:
- Strict, noEmit checking of `ts/**/*.ts` and `scripts/**/*.ts` with Bun types and `.ts` import extensions allowed

Facts:
- Excludes `ts/analysis/languages/fixtures/**` and `ts/analysis/fixtures/**` (test-only parse worker entries)

## Directory

- [`.`](../module-map.md)
