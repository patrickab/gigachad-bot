# `src/frontend/features/workbench/arrangement.ts`

Where a workbench's parts lie: chat and rendered pane share the center and the left sidebar, the editor opens in the…

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentPart`](#interface-DocumentPart) | type | ×3 | ×4 |  | `src/frontend/features/workbench/arrangement.ts:14` |
| [`WorkbenchPlaces`](#interface-WorkbenchPlaces) | interface | ×3 | ×3 |  | `src/frontend/features/workbench/arrangement.ts:106-110` |
| [`centered`](#interface-centered) | function | ×2 | ×3 | `view` in the center, and beside it what there is room for. | `src/frontend/features/workbench/arrangement.ts:54-58` |
| [`revealed`](#interface-revealed) | function | ×2 | ×2 | `part` in view, where it lies. | `src/frontend/features/workbench/arrangement.ts:72-75` |
| [`withEditor`](#interface-withEditor) | function | ×2 | ×4 | Without room for the editor beside chat and document, it joins the document. | `src/frontend/features/workbench/arrangement.ts:65-69` |
| [`isJoined`](#interface-isJoined) | function | ×1 | ×1 |  | `src/frontend/features/workbench/arrangement.ts:40-42` |
| [`reservedForEditor`](#interface-reservedForEditor) | function | ×1 | ×1 | What the document in the left sidebar leaves free for the editor besides the chat. | `src/frontend/features/workbench/arrangement.ts:32-34` |
| [`swapped`](#interface-swapped) | function | ×1 | ×1 |  | `src/frontend/features/workbench/arrangement.ts:60-62` |
| [`useWorkbenchPlaces`](#interface-useWorkbenchPlaces) | function | ×1 | ×1 | The places of the document `documentKey` names. Another document, and one opened again after null, starts from… | `src/frontend/features/workbench/arrangement.ts:128-134` |
| [`withSidebar`](#interface-withSidebar) | function | ×1 | ×2 |  | `src/frontend/features/workbench/arrangement.ts:44-46` |
| [`withoutChat`](#interface-withoutChat) | function | ×1 | ×3 | The document, and the editor if it is open, on all the room there is. The chat waits in the closed sidebar. | `src/frontend/features/workbench/arrangement.ts:49-51` |
| [`Arrangement`](#interface-Arrangement) | interface | ×0 | ×0 |  | `src/frontend/features/workbench/arrangement.ts:19-25` |
| [`CenterView`](#interface-CenterView) | type | ×0 | ×0 | What the center shows. The other one lies in the left sidebar. | `src/frontend/features/workbench/arrangement.ts:17` |
| [`FIRST_ARRANGEMENT`](#interface-FIRST_ARRANGEMENT) | constant | ×0 | ×0 |  | `src/frontend/features/workbench/arrangement.ts:27` |
| [`WorkbenchPart`](#interface-WorkbenchPart) | type | ×0 | ×0 |  | `src/frontend/features/workbench/arrangement.ts:15` |

<a id="interface-DocumentPart"></a>

**`DocumentPart`** · `src/frontend/features/workbench/arrangement.ts:14` · type · ×3 files · ×4 uses

```ts
export type DocumentPart
```

<a id="interface-WorkbenchPlaces"></a>

**`WorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:106-110` · interface · ×3 files · ×3 uses

```ts
export interface WorkbenchPlaces
```

<a id="interface-centered"></a>

**`centered`** · `src/frontend/features/workbench/arrangement.ts:54-58` · function · ×2 files · ×3 uses

```ts
export function centered(view: CenterView, from: Arrangement): Arrangement
```

`view` in the center, and beside it what there is room for.

<a id="interface-revealed"></a>

**`revealed`** · `src/frontend/features/workbench/arrangement.ts:72-75` · function · ×2 files · ×2 uses

```ts
export function revealed(part: WorkbenchPart, from: Arrangement): Arrangement
```

`part` in view, where it lies.

<a id="interface-withEditor"></a>

**`withEditor`** · `src/frontend/features/workbench/arrangement.ts:65-69` · function · ×2 files · ×4 uses

```ts
export function withEditor(isEditorOpen: boolean, from: Arrangement): Arrangement
```

Without room for the editor beside chat and document, it joins the document.

<a id="interface-isJoined"></a>

**`isJoined`** · `src/frontend/features/workbench/arrangement.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function isJoined({ center, isEditorOpen }: Arrangement): boolean
```

<a id="interface-reservedForEditor"></a>

**`reservedForEditor`** · `src/frontend/features/workbench/arrangement.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function reservedForEditor(isEditorOpen: boolean): number
```

What the document in the left sidebar leaves free for the editor besides the chat.

<a id="interface-swapped"></a>

**`swapped`** · `src/frontend/features/workbench/arrangement.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function swapped(from: Arrangement): Arrangement
```

<a id="interface-useWorkbenchPlaces"></a>

**`useWorkbenchPlaces`** · `src/frontend/features/workbench/arrangement.ts:128-134` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchPlaces(documentKey: string | null): WorkbenchPlaces
```

The places of the document `documentKey` names. Another document, and one opened again after null, starts from `FIRST_ARRANGEMENT`.

<a id="interface-withSidebar"></a>

**`withSidebar`** · `src/frontend/features/workbench/arrangement.ts:44-46` · function · ×1 files · ×2 uses

```ts
export function withSidebar(isOpen: boolean, from: Arrangement): Arrangement
```

<a id="interface-withoutChat"></a>

**`withoutChat`** · `src/frontend/features/workbench/arrangement.ts:49-51` · function · ×1 files · ×3 uses

```ts
export function withoutChat(from: Arrangement): Arrangement
```

The document, and the editor if it is open, on all the room there is. The chat waits in the closed sidebar.

<a id="interface-Arrangement"></a>

**`Arrangement`** · `src/frontend/features/workbench/arrangement.ts:19-25` · interface · ×0 files · ×0 uses

```ts
export interface Arrangement
```

<a id="interface-CenterView"></a>

**`CenterView`** · `src/frontend/features/workbench/arrangement.ts:17` · type · ×0 files · ×0 uses

```ts
export type CenterView
```

What the center shows. The other one lies in the left sidebar.

<a id="interface-FIRST_ARRANGEMENT"></a>

**`FIRST_ARRANGEMENT`** · `src/frontend/features/workbench/arrangement.ts:27` · constant · ×0 files · ×0 uses

```ts
export const FIRST_ARRANGEMENT: Arrangement
```

<a id="interface-WorkbenchPart"></a>

**`WorkbenchPart`** · `src/frontend/features/workbench/arrangement.ts:15` · type · ×0 files · ×0 uses

```ts
export type WorkbenchPart
```
