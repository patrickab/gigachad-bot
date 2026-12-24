# `src/c4/fqn.ts`

Helpers for dotted element names such as `shop.api.db`: parent, last name, ancestry and renaming.

A fully qualified name (FQN) identifies a diagram element by its path of parents. Planners, saved positions and the UI payload all derive hierarchy from these names.

Provides:
- Ancestry tests that respect the dot, so `shop` is no ancestor of `shopping`
- Renaming of a whole subtree of names from one old-to-new mapping

Facts:
- An element counts as within itself
- When several renames match a name, the first one in the mapping wins

## Directory

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/ops/apply.ts`](ops/apply.ts.md)
- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/pins.ts`](ops/pins.ts.md)
- [`src/c4/ops/plan-delete.ts`](ops/plan-delete.ts.md)
- [`src/c4/ops/plan-files.ts`](ops/plan-files.ts.md)
- [`src/c4/ops/plan-move.ts`](ops/plan-move.ts.md)
- [`src/c4/payload.ts`](payload.ts.md)
- [`src/c4/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`nameOf`](#interface-nameOf) | constant | ×4 | ×4 |  | `src/c4/fqn.ts:8` |
| [`parentOf`](#interface-parentOf) | constant | ×4 | ×5 |  | `src/c4/fqn.ts:3-6` |
| [`isWithin`](#interface-isWithin) | constant | ×3 | ×5 |  | `src/c4/fqn.ts:16` |
| [`mapPrefix`](#interface-mapPrefix) | constant | ×2 | ×4 | Rewrites `fqn` when it is, or lies under, a renamed or moved element. | `src/c4/fqn.ts:19-22` |
| [`topLevelOf`](#interface-topLevelOf) | constant | ×1 | ×1 | The top-level element `fqn` lies under, or `fqn` itself at the top level. | `src/c4/fqn.ts:11-14` |

<a id="interface-nameOf"></a>

**`nameOf`** · `src/c4/fqn.ts:8` · constant · ×4 files · ×4 uses

```ts
export const nameOf
```

<a id="interface-parentOf"></a>

**`parentOf`** · `src/c4/fqn.ts:3-6` · constant · ×4 files · ×5 uses

```ts
export const parentOf
```

<a id="interface-isWithin"></a>

**`isWithin`** · `src/c4/fqn.ts:16` · constant · ×3 files · ×5 uses

```ts
export const isWithin
```

<a id="interface-mapPrefix"></a>

**`mapPrefix`** · `src/c4/fqn.ts:19-22` · constant · ×2 files · ×4 uses

```ts
export const mapPrefix
```

Rewrites `fqn` when it is, or lies under, a renamed or moved element.

<a id="interface-topLevelOf"></a>

**`topLevelOf`** · `src/c4/fqn.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const topLevelOf
```

The top-level element `fqn` lies under, or `fqn` itself at the top level.
