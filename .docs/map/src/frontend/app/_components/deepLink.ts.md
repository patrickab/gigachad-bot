# `src/frontend/app/_components/deepLink.ts`

Reads the `?open=` link parameter that tells the app which chat, canvas or document to show at startup.

Factory previews use such links to open the chat or file they want to show. The app shell reads the link once at startup and then removes the parameter from the address.

Consumes:
- The `open` parameter: base64url-encoded JSON with a `kind`, and `history_file` for a chat or `path` and `project_slug` for an item

Provides:
- A checked target, or nothing when the parameter is absent or malformed; it never throws
- The address without the parameter, with the rest of the query and the hash kept

Facts:
- Only canvases, documents and architecture diagrams can be opened as items; any other kind is ignored
- Plain base64 is accepted too: the query parser turns its `+` into a space, which is turned back

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseOpenParam`](#interface-parseOpenParam) | function | ×1 | ×1 | Parse the `open` query parameter (base64url JSON); null when absent or malformed. | `src/frontend/app/_components/deepLink.ts:30-38` |
| [`withoutOpenParam`](#interface-withoutOpenParam) | function | ×1 | ×1 | `url`'s path, query and hash without the `open` parameter. | `src/frontend/app/_components/deepLink.ts:41-46` |

<a id="interface-parseOpenParam"></a>

**`parseOpenParam`** · `src/frontend/app/_components/deepLink.ts:30-38` · function · ×1 files · ×1 uses

```ts
export function parseOpenParam(search: string): DeepLinkTarget | null
```

Parse the `open` query parameter (base64url JSON); null when absent or malformed.

<a id="interface-withoutOpenParam"></a>

**`withoutOpenParam`** · `src/frontend/app/_components/deepLink.ts:41-46` · function · ×1 files · ×1 uses

```ts
export function withoutOpenParam(url: URL): string
```

`url`'s path, query and hash without the `open` parameter.
