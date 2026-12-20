# `src/frontend/features/factory/WaveTree.tsx`

The tree of factory waves and their tasks, with plan descriptions read from the memory store.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ContainerCard.tsx`](../../components/ui/ContainerCard.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](WaveOutcome.tsx.md)
- [`src/frontend/features/factory/usage.ts`](usage.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](waveTree.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveContainers`](#interface-WaveContainers) | function | ×1 | ×1 | The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one per… | `src/frontend/features/factory/WaveTree.tsx:123-134` |
| [`TagGroupDescription`](#interface-TagGroupDescription) | function | ×0 | ×0 | The description row of the wave at tag `path`: a toggle that reads the document `plan/&lt;path>.md` of its plan's… | `src/frontend/features/factory/WaveTree.tsx:50-56` |

<a id="interface-WaveContainers"></a>

**`WaveContainers`** · `src/frontend/features/factory/WaveTree.tsx:123-134` · function · ×1 files · ×1 uses

```tsx
export function WaveContainers({ group, ...props }: ContainerProps & { group: WaveGroup })
```

The waves of one column in their containers: a container per prefix of their tags (track, milestone) wrapping one
per wave. A wave with a one-segment tag has no outer container, nor has a wave alone in its group.

<a id="interface-TagGroupDescription"></a>

**`TagGroupDescription`** · `src/frontend/features/factory/WaveTree.tsx:50-56` · function · ×0 files · ×0 uses

```tsx
export function TagGroupDescription({ plan, path }: { plan: string; path: string })
```

The description row of the wave at tag `path`: a toggle that reads the document `plan/<path>.md` of its plan's
memory_store only once opened, so a closed row costs no read.
