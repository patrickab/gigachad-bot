# `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs`

?

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/`](../src.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/app.rs`](app.rs.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/app/handler.rs`](app/handler.rs.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/broken.rs`](broken.rs.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/lib.rs`](lib.rs.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Item`](#interface-Item) | class | ×4 | ×7 | An item of the store. It has a name. | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:6-8` |
| [`Kind`](#interface-Kind) | type | ×2 | ×1 | The kinds of items. | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:13-16` |
| [`Named`](#interface-Named) | type | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:18-20` |
| [`count`](#interface-count) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:27-29` |
| [`Id`](#interface-Id) | class | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:10` |
| [`Items`](#interface-Items) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:22` |
| [`LIMIT`](#interface-LIMIT) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:24` |
| [`item`](#interface-item) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:37-41` |

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:6-8` · class · ×4 files · ×7 uses

```rust
pub struct Item
```

An item of the store.
It has a name.

<a id="interface-Kind"></a>

**`Kind`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:13-16` · type · ×2 files · ×1 uses

```rust
pub enum Kind
```

The kinds of items.

<a id="interface-Named"></a>

**`Named`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:18-20` · type · ×1 files · ×0 uses

```rust
pub trait Named
```

<a id="interface-count"></a>

**`count`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:27-29` · function · ×1 files · ×1 uses

```rust
pub(crate) fn count() -> u32
```

<a id="interface-Id"></a>

**`Id`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:10` · class · ×0 files · ×0 uses

```rust
pub struct Id(pub u64)
```

<a id="interface-Items"></a>

**`Items`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:22` · type · ×0 files · ×0 uses

```rust
pub type Items = HashMap<u32, Item>
```

<a id="interface-LIMIT"></a>

**`LIMIT`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:24` · constant · ×0 files · ×0 uses

```rust
pub const LIMIT: u32
```

<a id="interface-item"></a>

**`item`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/rust/src/store.rs:37-41` · function · ×0 files · ×0 uses

```rust
macro_rules! item
```
