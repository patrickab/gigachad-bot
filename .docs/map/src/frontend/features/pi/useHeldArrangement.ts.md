# `src/frontend/features/pi/useHeldArrangement.ts`

Holds the inbox's order still while the pointer is over the list or the keyboard is in it, so that no row moves away…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/threads/inboxGroups.ts`](../threads/inboxGroups.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHeldArrangement`](#interface-useHeldArrangement) | function | ×1 | ×1 | `listProps(shown)` belong on the list, `shown` being the arrangement it shows; `held` is null while nothing holds it. | `src/frontend/features/pi/useHeldArrangement.ts:12-42` |

<a id="interface-useHeldArrangement"></a>

**`useHeldArrangement`** · `src/frontend/features/pi/useHeldArrangement.ts:12-42` · function · ×1 files · ×1 uses

```ts
export function useHeldArrangement()
```

`listProps(shown)` belong on the list, `shown` being the arrangement it shows; `held` is null while nothing holds it.
