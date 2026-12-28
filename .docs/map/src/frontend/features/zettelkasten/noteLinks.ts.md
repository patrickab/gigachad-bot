# `src/frontend/features/zettelkasten/noteLinks.ts`

Turns `[[name]]` links and note images into Markdown the app can draw, and finds which notes link to which.

Consumes:
- The `links` each note entry carries, found by genai-host

Provides:
- Note links and images rewritten outside code
- Backlinks and linked pairs for the graph

Invariants:
- Its rule for code and links must match genai-host/src/zettelkasten/store.ts; a changed rule needs a case in genai-host/test/noteLinkCases.json, which both sides' tests read

Facts:
- Images are read through /api/pi/zettelkasten/image

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/NoteGraph.tsx`](NoteGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`linkPairs`](#interface-linkPairs) | function | ×1 | ×1 | Every two of `notes` with a link between them, once, whichever way it points. | `src/frontend/features/zettelkasten/noteLinks.ts:39-43` |
| [`linkedNote`](#interface-linkedNote) | function | ×1 | ×1 | The note a link's `href` names, null for any other link. | `src/frontend/features/zettelkasten/noteLinks.ts:31-33` |
| [`linkingTo`](#interface-linkingTo) | constant | ×1 | ×1 | The notes among `notes` that link to `name`. | `src/frontend/features/zettelkasten/noteLinks.ts:36` |
| [`withNoteImages`](#interface-withNoteImages) | function | ×1 | ×1 | `body` with the images of the zettelkasten's own `imgs` folder read through the backend, wherever its note lies. | `src/frontend/features/zettelkasten/noteLinks.ts:26-28` |
| [`withNoteLinks`](#interface-withNoteLinks) | function | ×1 | ×1 | `body` with its note links as Markdown links, named by `titleOf` where they bring no text. | `src/frontend/features/zettelkasten/noteLinks.ts:14-20` |

<a id="interface-linkPairs"></a>

**`linkPairs`** · `src/frontend/features/zettelkasten/noteLinks.ts:39-43` · function · ×1 files · ×1 uses

```ts
export function linkPairs(notes: readonly ZettelkastenEntry[]): [string, string][]
```

Every two of `notes` with a link between them, once, whichever way it points.

<a id="interface-linkedNote"></a>

**`linkedNote`** · `src/frontend/features/zettelkasten/noteLinks.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function linkedNote(href: string | null | undefined): string | null
```

The note a link's `href` names, null for any other link.

<a id="interface-linkingTo"></a>

**`linkingTo`** · `src/frontend/features/zettelkasten/noteLinks.ts:36` · constant · ×1 files · ×1 uses

```ts
export const linkingTo
```

The notes among `notes` that link to `name`.

<a id="interface-withNoteImages"></a>

**`withNoteImages`** · `src/frontend/features/zettelkasten/noteLinks.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function withNoteImages(body: string): string
```

`body` with the images of the zettelkasten's own `imgs` folder read through the backend, wherever its note lies.

<a id="interface-withNoteLinks"></a>

**`withNoteLinks`** · `src/frontend/features/zettelkasten/noteLinks.ts:14-20` · function · ×1 files · ×1 uses

```ts
export function withNoteLinks(body: string, titleOf: (name: string) => string | undefined): string
```

`body` with its note links as Markdown links, named by `titleOf` where they bring no text.
