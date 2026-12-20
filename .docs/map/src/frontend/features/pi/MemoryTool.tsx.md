# `src/frontend/features/pi/MemoryTool.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/domain/memoryTool.ts`](../../lib/domain/memoryTool.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryOpLines`](#interface-MemoryOpLines) | function | ×0 | ×0 | An `apply_memory_ops` call's ops, one line each: marker, id or path, text. | `src/frontend/features/pi/MemoryTool.tsx:10-22` |

<a id="interface-MemoryOpLines"></a>

**`MemoryOpLines`** · `src/frontend/features/pi/MemoryTool.tsx:10-22` · function · ×0 files · ×0 uses

```tsx
export function MemoryOpLines({ ops }: { ops: MemoryOpLine[] })
```

An `apply_memory_ops` call's ops, one line each: marker, id or path, text.
