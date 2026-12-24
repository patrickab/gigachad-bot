# `packages/memory-store/ts/repo_map/analysis/languages/rust.ts`

Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup.

Consumes:
- The Rust tree-sitter grammar's node names, which the queries are written against
- The position of the nearest `Cargo.toml`, which marks the crate; its content is not used

Provides:
- Candidate files for a Rust module path within its own crate

Invariants:
- VERSION must be bumped with any change to the queries or functions, else the parse cache keeps serving old results

Facts:
- The crate's sources are assumed under `src/` beside `Cargo.toml`: a crate with another source path gets no `crate::` edges
- Paths into another crate give no candidate, so there are no edges between workspace crates
- Items inside an inline `mod x { }` or an `impl` are not listed as definitions
- Grouped `use` statements are read one nesting level deep; deeper groups, and entries with a path of their own inside a nested group (`a::{b::{c::D}}`), are missed
- Top-level functions, macros, types, traits, constants and statics are offered even without `pub`, since child modules reach them through `super::`; `exported` reflects `pub` or `#[macro_export]`
- `mod x;` counts the members the file reaches through `x::`

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/comments.ts`](comments.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rustUnit`](#interface-rustUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/rust.ts:234-252` |

<a id="interface-rustUnit"></a>

**`rustUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/rust.ts:234-252` · constant · ×1 files · ×1 uses

```ts
export const rustUnit: LanguageUnit
```
