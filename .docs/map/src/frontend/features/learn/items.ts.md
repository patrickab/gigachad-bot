# `src/frontend/features/learn/items.ts`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)
- [`src/frontend/features/learn/LearnSessionLink.tsx`](LearnSessionLink.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](LearnSidebar.tsx.md)
- [`src/frontend/features/learn/LearnSurface.tsx`](LearnSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`learnItem`](#interface-learnItem) | function | ×4 | ×11 | Workspace item that shows `view` in the learn frame, opened from project `projectSlug` (null outside projects). | `src/frontend/features/learn/items.ts:5-7` |
| [`OpenItem`](#interface-OpenItem) | type | ×2 | ×3 | Opens a learn item in the current tab, or a new one when `inNewTab`. | `src/frontend/features/learn/items.ts:17` |
| [`learnTitle`](#interface-learnTitle) | function | ×1 | ×1 | Tab title of a learn tab showing `view`: a session's own title once `sessions` holds it. | `src/frontend/features/learn/items.ts:10-14` |

<a id="interface-learnItem"></a>

**`learnItem`** · `src/frontend/features/learn/items.ts:5-7` · function · ×4 files · ×11 uses

```ts
export function learnItem(view: LearnView, projectSlug: string | null = null): WorkspaceItem
```

Workspace item that shows `view` in the learn frame, opened from project `projectSlug` (null outside projects).

<a id="interface-OpenItem"></a>

**`OpenItem`** · `src/frontend/features/learn/items.ts:17` · type · ×2 files · ×3 uses

```ts
export type OpenItem
```

Opens a learn item in the current tab, or a new one when `inNewTab`.

<a id="interface-learnTitle"></a>

**`learnTitle`** · `src/frontend/features/learn/items.ts:10-14` · function · ×1 files · ×1 uses

```ts
export function learnTitle(view: LearnView, sessions: readonly LearnSession[] = []): string
```

Tab title of a learn tab showing `view`: a session's own title once `sessions` holds it.
