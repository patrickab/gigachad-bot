# `src/frontend/features/mobile/factory/FactoryRows.tsx`

The phone factory's list rows: a wave with its progress and a task, each opening its own page.

Consumes:
- The factory's wave and task rows, and the shared task status wording and tones

Provides:
- Which waves are over: merged or cancelled
- The status tone of a wave, also used by the wave's page

Facts:
- A wave that wants attention is toned as error when interrupted or blocked
- The progress segments are left out for a finished wave or one without tasks
- A task with an open question shows the question in place of its status line

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](../../factory/waveTree.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](WaveScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../thread/ThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveRow`](#interface-WaveRow) | function | ×2 | ×5 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:24-41` |
| [`isWaveFinal`](#interface-isWaveFinal) | constant | ×2 | ×5 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:15` |
| [`TaskRow`](#interface-TaskRow) | function | ×1 | ×3 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:43-55` |
| [`waveTone`](#interface-waveTone) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/FactoryRows.tsx:17-22` |

<a id="interface-WaveRow"></a>

**`WaveRow`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:24-41` · function · ×2 files · ×5 uses

```tsx
export function WaveRow({ wave }: { wave: FactoryWaveRow })
```

<a id="interface-isWaveFinal"></a>

**`isWaveFinal`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:15` · constant · ×2 files · ×5 uses

```tsx
export const isWaveFinal
```

<a id="interface-TaskRow"></a>

**`TaskRow`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:43-55` · function · ×1 files · ×3 uses

```tsx
export function TaskRow({ task }: { task: FactoryTask })
```

<a id="interface-waveTone"></a>

**`waveTone`** · `src/frontend/features/mobile/factory/FactoryRows.tsx:17-22` · function · ×1 files · ×1 uses

```tsx
export function waveTone(wave: FactoryWaveRow): StatusTone
```
