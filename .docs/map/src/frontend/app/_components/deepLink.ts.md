# `src/frontend/app/_components/deepLink.ts`

Reads the `?open=` link parameter that tells the app which chat or workspace item to show at startup.

A link into a claimed app lands on its sample content through this parameter. The app shell reads it once at startup and then removes it from the address, unless it is malformed.

Consumes:
- The `open` parameter: base64url-encoded JSON with a `kind`, plus `history_file` for a chat, `thread_id` and `cwd` for an agent thread, or `path` for another item, and an optional `project_slug`

Provides:
- A checked target, or nothing when the parameter is absent or malformed; it never throws
- The address without the parameter, with the rest of the query and the hash kept

Facts:
- Canvas, document, architecture, workbench, diff, factory and agent thread links open items; any other kind is ignored
- Diff and factory items carry no project: their `path` is a disk path
- Plain base64 is accepted too: the query parser turns its `+` into a space, which is turned back

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../../features/factory/items.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseOpenParam`](#interface-parseOpenParam) | function | ×1 | ×1 | Parse the `open` query parameter (base64url JSON); null when absent or malformed. | `src/frontend/app/_components/deepLink.ts:51-59` |
| [`withoutOpenParam`](#interface-withoutOpenParam) | function | ×1 | ×1 | `url`'s path, query and hash without the `open` parameter. | `src/frontend/app/_components/deepLink.ts:62-67` |

<a id="interface-parseOpenParam"></a>

**`parseOpenParam`** · `src/frontend/app/_components/deepLink.ts:51-59` · function · ×1 files · ×1 uses

```ts
export function parseOpenParam(search: string): DeepLinkTarget | null
```

Parse the `open` query parameter (base64url JSON); null when absent or malformed.

<a id="interface-withoutOpenParam"></a>

**`withoutOpenParam`** · `src/frontend/app/_components/deepLink.ts:62-67` · function · ×1 files · ×1 uses

```ts
export function withoutOpenParam(url: URL): string
```

`url`'s path, query and hash without the `open` parameter.
