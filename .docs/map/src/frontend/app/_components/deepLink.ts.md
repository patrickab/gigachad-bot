# `src/frontend/app/_components/deepLink.ts`

?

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
