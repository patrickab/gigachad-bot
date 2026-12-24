# `src/c4/tsconfig.json`

TypeScript settings of the diagram service, type-check only since Node runs the sources directly.

Provides:
- Strict type checking of the service's root and `ops/` files

Invariants:
- Only erasable TypeScript syntax is allowed (no enums, no parameter properties), because Node merely strips the types

Facts:
- Imports name the `.ts` file extension, which Node needs to resolve them
- A new subdirectory is not checked until it is added to `include`

## Directory

- [`src/c4/`](../c4.md)
