# `src/c4/ops/pins.ts`

Updates saved diagram positions when elements are renamed or moved and when the user arranges a view.

Consumes:
- Saved positions per view and the old-to-new names an edit reports

Provides:
- Saved positions that follow an element and its whole subtree to a new name, in every view
- Application of position changes to one view

Invariants:
- Inputs are never mutated; a changed copy is returned

Facts:
- A bend of zero is stored as no bend
- Changing any position creates the view's entry, which turns it from automatic into hand-arranged layout

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/layout.ts`](../layout.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`patchPins`](#interface-patchPins) | function | ×2 | ×2 | A null entry unpins: the node returns to LikeC4's placement, the connection straightens (a zero bend does too). | `src/c4/ops/pins.ts:19-30` |
| [`renamePins`](#interface-renamePins) | function | ×1 | ×1 | Saved positions follow renamed and moved elements. | `src/c4/ops/pins.ts:7-16` |

<a id="interface-patchPins"></a>

**`patchPins`** · `src/c4/ops/pins.ts:19-30` · function · ×2 files · ×2 uses

```ts
export function patchPins(pins: Pins, op: Op<'layout'>): Pins
```

A null entry unpins: the node returns to LikeC4's placement, the connection straightens (a zero bend does too).

<a id="interface-renamePins"></a>

**`renamePins`** · `src/c4/ops/pins.ts:7-16` · function · ×1 files · ×1 uses

```ts
export function renamePins(pins: Pins, renames: Record<string, string>): Pins
```

Saved positions follow renamed and moved elements.
