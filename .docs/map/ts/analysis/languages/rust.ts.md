# `ts/analysis/languages/rust.ts`

Language unit for Rust: item definitions, `use`/`mod` imports, doc comments and crate-local module resolution.

Data and small pure functions the generic analysis layer runs; it parses nothing itself.

Consumes:
- commentDocumentation (comments.ts)
- LanguageUnit and ImportResolution shapes (unit.ts)
- tree-sitter rust grammar node names via queries

Provides:
- rustUnit

Invariants:
- Exported: any `pub` item, a `#[macro_export]` macro and names of `pub use`; every file-level item is offered since child modules may reach it via `super::`
- Items inside inline mods, impls or functions are no definitions
- Resolution stays within the crate of the nearest Cargo.toml (`src/` is `crate::`); a path of another crate gives no candidate
- Module x of directory d is d/x.rs else d/x/mod.rs; the crate root is src/lib.rs else src/main.rs
- `mod x;` and `use a::{self}` bind the module and count members reached through it; `pub use` both uses and hands on its names

Facts:
- Unit version is 3

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imports

- [`ts/analysis/languages/comments.ts`](comments.ts.md)
- [`ts/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`ts/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rustUnit`](#interface-rustUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/rust.ts:234-252` |

<a id="interface-rustUnit"></a>

**`rustUnit`** · `ts/analysis/languages/rust.ts:234-252` · constant · ×1 files · ×1 uses

```ts
export const rustUnit: LanguageUnit
```
