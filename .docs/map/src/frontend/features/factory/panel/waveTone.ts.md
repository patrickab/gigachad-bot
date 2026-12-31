# `src/frontend/features/factory/panel/waveTone.ts`

The tone of a wave's dot, and whether the wave has ended.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/states.ts`](../states.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isWaveFinal`](#interface-isWaveFinal) | constant | ×4 | ×6 |  | `src/frontend/features/factory/panel/waveTone.ts:5` |
| [`waveTone`](#interface-waveTone) | function | ×3 | ×2 |  | `src/frontend/features/factory/panel/waveTone.ts:7-12` |

<a id="interface-isWaveFinal"></a>

**`isWaveFinal`** · `src/frontend/features/factory/panel/waveTone.ts:5` · constant · ×4 files · ×6 uses

```ts
export const isWaveFinal
```

<a id="interface-waveTone"></a>

**`waveTone`** · `src/frontend/features/factory/panel/waveTone.ts:7-12` · function · ×3 files · ×2 uses

```ts
export function waveTone(wave: FactoryWaveRow): StatusTone
```
