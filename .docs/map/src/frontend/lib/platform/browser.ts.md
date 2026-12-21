# `src/frontend/lib/platform/browser.ts`

The browser platform, and the Web API helpers the desktop platform shares with it.

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/index.ts`](index.ts.md)

## Imported by

- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)
- [`src/frontend/lib/platform/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browserPlatform`](#interface-browserPlatform) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:27-45` |
| [`notifyThroughWebApi`](#interface-notifyThroughWebApi) | function | ×1 | ×1 | Show a notification through the Web Notification API, asking for permission once; skipped when refused or absent. | `src/frontend/lib/platform/browser.ts:7-12` |
| [`pickFilesThroughInput`](#interface-pickFilesThroughInput) | function | ×1 | ×1 | Open the file chooser and resolve with the chosen files, none when cancelled. | `src/frontend/lib/platform/browser.ts:15-25` |

<a id="interface-browserPlatform"></a>

**`browserPlatform`** · `src/frontend/lib/platform/browser.ts:27-45` · constant · ×1 files · ×1 uses

```ts
export const browserPlatform: Platform
```

<a id="interface-notifyThroughWebApi"></a>

**`notifyThroughWebApi`** · `src/frontend/lib/platform/browser.ts:7-12` · function · ×1 files · ×1 uses

```ts
export async function notifyThroughWebApi(title: string, options?: { body?: string; tag?: string }): Promise<void>
```

Show a notification through the Web Notification API, asking for permission once; skipped when refused or absent.

<a id="interface-pickFilesThroughInput"></a>

**`pickFilesThroughInput`** · `src/frontend/lib/platform/browser.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function pickFilesThroughInput(options?: { multiple?: boolean; accept?: string }): Promise<File[]>
```

Open the file chooser and resolve with the chosen files, none when cancelled.
