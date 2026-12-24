# `src/c4/tsconfig.json`

TypeScript settings of the diagram service, type-check only since Node runs the sources directly.

Provides:
- Strict type checking of the service's root and `ops/` files

Invariants:
- Only erasable TypeScript syntax is allowed (no enums, no parameter properties), because Node merely strips the types

Facts:
- Imports name the `.ts` file extension, which Node needs to resolve them
- A file in a new subdirectory that no checked file imports, such as a test, is not checked until the directory is added to `include`

## Directory

- [`src/c4/`](../c4.md)
