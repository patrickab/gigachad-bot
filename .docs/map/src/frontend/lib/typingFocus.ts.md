# `src/frontend/lib/typingFocus.ts`

Quiets the app while the user types a message: `data-typing` on the page's root, which app/globals.css turns into a…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`installTypingFocus`](#interface-installTypingFocus) | function | ×1 | ×1 | Starts to watch the page for typing and returns what ends it. | `src/frontend/lib/typingFocus.ts:15-47` |

<a id="interface-installTypingFocus"></a>

**`installTypingFocus`** · `src/frontend/lib/typingFocus.ts:15-47` · function · ×1 files · ×1 uses

```ts
export function installTypingFocus(): () => void
```

Starts to watch the page for typing and returns what ends it.
