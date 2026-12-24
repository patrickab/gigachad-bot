# `packages/memory-store/apps/repo-map-explorer/page/address.ts`

Turns a server address as the user pasted it into the exact page address the explorer app opens.

Consumes:
- Free text from the address prompt

Provides:
- A normalised http or https address, or an error the prompt can show

Invariants:
- The result always ends with `/`: the explorer page requests everything relative to itself, so a reverse proxy's path prefix works only with the slash

Facts:
- Https is assumed when no scheme is given; query and fragment are dropped
- Quotes, backticks and angle brackets around a pasted address are stripped
- The Rust side rechecks only the shape, so the two rules must agree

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
