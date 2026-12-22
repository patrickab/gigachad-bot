# `packages/memory-store/apps/repo-map-explorer/page/address.ts`

Normalises an explorer server address as a user pastes it into the absolute page URL the app's window loads.

## Directory

- [`packages/memory-store/apps/repo-map-explorer/page/`](../page.md)

## Imported by

- [`packages/memory-store/apps/repo-map-explorer/page/main.ts`](main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`normalizeServerAddress`](#interface-normalizeServerAddress) | function | ×1 | ×1 | `input` as `http(s)://host[:port]/[path/]`: https when no scheme is given, query and fragment dropped. | `packages/memory-store/apps/repo-map-explorer/page/address.ts:11-23` |

<a id="interface-normalizeServerAddress"></a>

**`normalizeServerAddress`** · `packages/memory-store/apps/repo-map-explorer/page/address.ts:11-23` · function · ×1 files · ×1 uses

```ts
export function normalizeServerAddress(input: string): string
```

`input` as `http(s)://host[:port]/[path/]`: https when no scheme is given, query and fragment dropped.
