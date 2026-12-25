# `src/frontend/lib/platform/browser.ts`

The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses.

The platform object used in a normal browser and during the static prerender, for things that differ from the Linux desktop app. Code outside `lib/platform` asks the platform object for its kind, feature support, server address, desktop mode and file picking, but not for notifications or external links. Agent-run notifications call the Notification API directly, and links are plain anchors and `window.open` calls, which the desktop version intercepts for http(s) URLs of another origin.

Consumes:
- Web Notification API; in the desktop app the notification plugin's shim backs the same API
- The browser's file input element for picking files

Provides:
- Notifications that ask for permission each time while the user has not decided, and are silently skipped when refused or unsupported
- A file picker that resolves with an empty list when cancelled, never rejects
- External links open in a new tab without opener or referrer

Invariants:
- Reading or setting the desktop mode and setting a server origin fail here: callers check the platform kind first
- The server origin is always null: the browser talks to the server that served it

Facts:
- Mode reading throws synchronously, while the two setters return rejected promises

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
