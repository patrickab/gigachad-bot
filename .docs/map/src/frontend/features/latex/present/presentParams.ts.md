# `src/frontend/features/latex/present/presentParams.ts`

Defines the address of a presentation window: which PDF, which role and which sync channel it carries.

Provides:
- Building and parsing of the `/present` query, so opener and opened window agree on it
- Opens a presentation window as a popup, null when the browser blocks it

Invariants:
- Building and parsing must name the same query parameters; an incomplete or unknown role parses to null

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/present/page.tsx`](../../../app/present/page.tsx.md)
- [`src/frontend/features/latex/present/PresentButton.tsx`](PresentButton.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/useAudienceWindow.ts`](useAudienceWindow.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PresentParams`](#interface-PresentParams) | interface | ×2 | ×2 | One presentation window: the PDF it shows, its role and the BroadcastChannel its slide position syncs on. | `src/frontend/features/latex/present/presentParams.ts:6-10` |
| [`openPresentWindow`](#interface-openPresentWindow) | function | ×2 | ×2 | Open one presentation window as a popup, so it can be moved to another screen. Null when the browser blocks it. | `src/frontend/features/latex/present/presentParams.ts:18-20` |
| [`parsePresentQuery`](#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |
| [`PresentRole`](#interface-PresentRole) | type | ×0 | ×0 |  | `src/frontend/features/latex/present/presentParams.ts:3` |
| [`presentHref`](#interface-presentHref) | function | ×0 | ×0 | The `/present` route of one presentation window. | `src/frontend/features/latex/present/presentParams.ts:13-15` |

<a id="interface-PresentParams"></a>

**`PresentParams`** · `src/frontend/features/latex/present/presentParams.ts:6-10` · interface · ×2 files · ×2 uses

```ts
export interface PresentParams
```

One presentation window: the PDF it shows, its role and the BroadcastChannel its slide position syncs on.

<a id="interface-openPresentWindow"></a>

**`openPresentWindow`** · `src/frontend/features/latex/present/presentParams.ts:18-20` · function · ×2 files · ×2 uses

```ts
export function openPresentWindow(params: PresentParams): Window | null
```

Open one presentation window as a popup, so it can be moved to another screen. Null when the browser blocks it.

<a id="interface-parsePresentQuery"></a>

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.

<a id="interface-PresentRole"></a>

**`PresentRole`** · `src/frontend/features/latex/present/presentParams.ts:3` · type · ×0 files · ×0 uses

```ts
export type PresentRole
```

<a id="interface-presentHref"></a>

**`presentHref`** · `src/frontend/features/latex/present/presentParams.ts:13-15` · function · ×0 files · ×0 uses

```ts
export function presentHref({ pdfUrl, role, channel }: PresentParams): string
```

The `/present` route of one presentation window.
