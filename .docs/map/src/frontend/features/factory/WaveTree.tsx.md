# `src/frontend/features/factory/WaveTree.tsx`

The tree of factory waves and their tasks: a container per track, milestone and wave.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ContainerCard.tsx`](../../components/ui/ContainerCard.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](WaveOutcome.tsx.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](waveTree.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveContainers`](#interface-WaveContainers) | function | ×1 | ×1 | The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one per… | `src/frontend/features/factory/WaveTree.tsx:74-85` |

<a id="interface-WaveContainers"></a>

**`WaveContainers`** · `src/frontend/features/factory/WaveTree.tsx:74-85` · function · ×1 files · ×1 uses

```tsx
export function WaveContainers({ group, ...props }: ContainerProps & { group: WaveGroup })
```

The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one
per wave. A wave with a one-segment tag has no outer container, nor has a wave alone in its group.
