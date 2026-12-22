# `src/frontend/features/pi/InjectedContext.tsx`

The row of a `contextInjected` thread item (contract engine-choice, "A background process that ended"): one thin line…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InjectedContextRow`](#interface-InjectedContextRow) | function | ×1 | ×1 | An injected context's row: one line, expanding to its output or text. | `src/frontend/features/pi/InjectedContext.tsx:28-60` |

<a id="interface-InjectedContextRow"></a>

**`InjectedContextRow`** · `src/frontend/features/pi/InjectedContext.tsx:28-60` · function · ×1 files · ×1 uses

```tsx
export function InjectedContextRow({ item }: { item: Extract<ThreadItem, { kind: "contextInjected" }> })
```

An injected context's row: one line, expanding to its output or text.
