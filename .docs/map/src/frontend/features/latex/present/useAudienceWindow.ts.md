# `src/frontend/features/latex/present/useAudienceWindow.ts`

Opens the audience's window from the presenter's and tracks whether it is open, closed or blocked.

Consumes:
- Browser popups, which are blocked unless opened from a click or key handler

Provides:
- Focuses the audience window instead of opening a second one

State:
- The window handle in a ref and its status in component state; both are lost when the presenter window reloads

Facts:
- The user closing the audience window is noticed by polling once per second

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/features/latex/present/presentParams.ts`](presentParams.ts.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](PresenterView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AudienceWindow`](#interface-AudienceWindow) | interface | ×1 | ×1 |  | `src/frontend/features/latex/present/useAudienceWindow.ts:11-15` |
| [`useAudienceWindow`](#interface-useAudienceWindow) | function | ×1 | ×1 | The audience window the presenter opens. Its status falls back to closed once the audience closes it. | `src/frontend/features/latex/present/useAudienceWindow.ts:18-40` |
| [`AudienceStatus`](#interface-AudienceStatus) | type | ×0 | ×0 |  | `src/frontend/features/latex/present/useAudienceWindow.ts:9` |

<a id="interface-AudienceWindow"></a>

**`AudienceWindow`** · `src/frontend/features/latex/present/useAudienceWindow.ts:11-15` · interface · ×1 files · ×1 uses

```ts
export interface AudienceWindow
```

<a id="interface-useAudienceWindow"></a>

**`useAudienceWindow`** · `src/frontend/features/latex/present/useAudienceWindow.ts:18-40` · function · ×1 files · ×1 uses

```ts
export function useAudienceWindow(params: PresentParams): AudienceWindow
```

The audience window the presenter opens. Its status falls back to closed once the audience closes it.

<a id="interface-AudienceStatus"></a>

**`AudienceStatus`** · `src/frontend/features/latex/present/useAudienceWindow.ts:9` · type · ×0 files · ×0 uses

```ts
export type AudienceStatus
```
