# `src/frontend/lib/platform/browser.ts`

The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses.

Code outside `lib/platform` asks the platform object for its kind, server address, desktop mode and file picking, but not for notifications or external links. Agent-run notifications call the Notification API directly, and links are plain anchors and `window.open` calls, which the desktop version intercepts for http(s) URLs of another origin.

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
- In the desktop app a notification cannot be closed or replaced, and a click on it does nothing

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
| [`browserPlatform`](#interface-browserPlatform) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:49-67` |
| [`closeWebNotification`](#interface-closeWebNotification) | function | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:18-22` |
| [`notifyThroughWebApi`](#interface-notifyThroughWebApi) | function | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:24-35` |
| [`pickFilesThroughInput`](#interface-pickFilesThroughInput) | function | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:37-47` |

<a id="interface-browserPlatform"></a>

**`browserPlatform`** · `src/frontend/lib/platform/browser.ts:49-67` · constant · ×1 files · ×1 uses

```ts
export const browserPlatform: Platform
```

<a id="interface-closeWebNotification"></a>

**`closeWebNotification`** · `src/frontend/lib/platform/browser.ts:18-22` · function · ×1 files · ×1 uses

```ts
export function closeWebNotification(tag: string): void
```

<a id="interface-notifyThroughWebApi"></a>

**`notifyThroughWebApi`** · `src/frontend/lib/platform/browser.ts:24-35` · function · ×1 files · ×1 uses

```ts
export async function notifyThroughWebApi(title: string, { body, tag, onClick, isObsolete }: NotificationDetails): Promise<void>
```

<a id="interface-pickFilesThroughInput"></a>

**`pickFilesThroughInput`** · `src/frontend/lib/platform/browser.ts:37-47` · function · ×1 files · ×1 uses

```ts
export function pickFilesThroughInput(options?: { multiple?: boolean; accept?: string }): Promise<File[]>
```
