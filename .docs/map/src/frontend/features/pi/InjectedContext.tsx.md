# `src/frontend/features/pi/InjectedContext.tsx`

Draws the thin transcript line for text the system put into an agent's context, such as an ended background process

An agent sometimes receives text nobody typed, for example the notice that a background process ended. This row makes that visible in the turn where it happened and expands to the details.

Consumes:
- `contextInjected` thread items, with the process-exit part the transcript paired with them
- The shared wording of injected-context labels, also used by the phone's transcript

Provides:
- One row per injection, styled like the folded and pruned context rows

State:
- Whether the row is expanded, per mounted row

Facts:
- For an ended process the expanded text is the process's last output, which only people see, not the text the agent got
- For any other injection the expanded text is what the agent got
- A process injection without a paired exit part does not expand; one with empty output expands to `(no output)`

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InjectedContextRow`](#interface-InjectedContextRow) | function | ×1 | ×1 | An injected context's row: one line, expanding to its output or text. | `src/frontend/features/pi/InjectedContext.tsx:30-65` |

<a id="interface-InjectedContextRow"></a>

**`InjectedContextRow`** · `src/frontend/features/pi/InjectedContext.tsx:30-65` · function · ×1 files · ×1 uses

```tsx
export function InjectedContextRow({ item }: { item: Extract<ThreadItem, { kind: "contextInjected" }> })
```

An injected context's row: one line, expanding to its output or text.
