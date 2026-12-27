# `src/frontend/features/factory/WaveTree.tsx`

Nested containers of a board column: tracks and milestones around waves, waves around their done tasks

Keeps related waves of a larger plan together on the factory board. Each container shows progress and spend, and a wave also its stage, supervisor session and outcome.

Consumes:
- Wave rows of one column already grouped by tag prefix
- How to draw a task card, passed in by the board, so cards are the same inside and outside containers
- The detail of an open wave (`useWaveDetail`): reviews, failed gates and merge

Facts:
- A group holding exactly one wave and no subgroup is skipped and the wave drawn directly
- The counts differ by level: done tasks of all tasks on a wave, merged waves of all waves on a group
- A closed wave container reads nothing: the outcome is mounted only while its container is open, and mounting reads it
- An open container reads `waves.get` again each time the wave's row moves

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ContainerCard.tsx`](../../components/ui/ContainerCard.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](WaveOutcome.tsx.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](waveTree.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveContainers`](#interface-WaveContainers) | function | ×1 | ×1 | The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one per… | `src/frontend/features/factory/WaveTree.tsx:89-100` |

<a id="interface-WaveContainers"></a>

**`WaveContainers`** · `src/frontend/features/factory/WaveTree.tsx:89-100` · function · ×1 files · ×1 uses

```tsx
export function WaveContainers({ group, ...props }: ContainerProps & { group: WaveGroup })
```

The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one
per wave. A wave with a one-segment tag has no outer container, nor has a wave alone in its group.
