# `src/c4/package.json`

Package manifest of the diagram service: its Node version, run, test and type-check commands and LikeC4 dependencies.

Consumes:
- Node 22.18 or newer, which runs the TypeScript sources directly without a build step

Provides:
- Commands to start the service, run its tests with Node's test runner and type-check it

Invariants:
- The two LikeC4 packages carry the same exact version

Facts:
- Runtime dependencies are pinned exactly; the service reads LikeC4 internals that the public API does not cover, so an upgrade needs `ast.ts` and the grammar property names used in `ops/` rechecked
- A member of the root bun workspace: its packages lie in the root's node_modules, and an override for them belongs in the root manifest
- `@types/node` has an open range so that it shares the version the other members resolve to

## Directory

- [`src/c4/`](../c4.md)
