# `src/frontend/lib/platform/browser.ts`

The web-browser version of the platform layer, plus the notification and file-picker helpers the desktop app reuses.

The frontend reaches things that differ between browser and Linux desktop app (notifications, external links, server address) through one platform object. This is the object used in a normal browser and during the static prerender.

Consumes:
- Web Notification API; in the desktop app the notification plugin's shim backs the same API
- The browser's file input element for picking files

Provides:
- Notifications that ask for permission while the user has not decided, and are skipped when refused, unsupported or obsolete once the permission is settled
- One notification per tag: a new one closes the earlier one, closing by tag is offered, and a click focuses the window, runs the caller's handler and closes it
- A file picker that resolves with an empty list when cancelled
- External links open in a new tab without opener or referrer

Invariants:
- Reading or setting the desktop mode and setting a server origin fail here: callers check the platform kind first
- The server origin is always null: the browser talks to the server that served it
- A notification without `close` must neither keep the next one from showing nor make closing throw

State:
- The latest notification per tag and the pending permission request, in module memory

Facts:
- The desktop shim's notifications have no `close` and never fire `onclick`
- Concurrent notifications share one permission request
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
| [`browserPlatform`](#interface-browserPlatform) | constant | ×1 | ×1 |  | `src/frontend/lib/platform/browser.ts:53-72` |
| [`closeWebNotification`](#interface-closeWebNotification) | function | ×1 | ×1 | Close the notification shown under `tag`, if any. | `src/frontend/lib/platform/browser.ts:22-25` |
| [`notifyThroughWebApi`](#interface-notifyThroughWebApi) | function | ×1 | ×1 | Show a notification through the Web Notification API; skipped when refused, absent or obsolete by then. | `src/frontend/lib/platform/browser.ts:28-38` |
| [`pickFilesThroughInput`](#interface-pickFilesThroughInput) | function | ×1 | ×1 | Open the file chooser and resolve with the chosen files, none when cancelled. | `src/frontend/lib/platform/browser.ts:41-51` |

<a id="interface-browserPlatform"></a>

**`browserPlatform`** · `src/frontend/lib/platform/browser.ts:53-72` · constant · ×1 files · ×1 uses

```ts
export const browserPlatform: Platform
```

<a id="interface-closeWebNotification"></a>

**`closeWebNotification`** · `src/frontend/lib/platform/browser.ts:22-25` · function · ×1 files · ×1 uses

```ts
export function closeWebNotification(tag: string): void
```

Close the notification shown under `tag`, if any.

<a id="interface-notifyThroughWebApi"></a>

**`notifyThroughWebApi`** · `src/frontend/lib/platform/browser.ts:28-38` · function · ×1 files · ×1 uses

```ts
export async function notifyThroughWebApi(title: string, { body, tag, onClick, isObsolete }: NotificationDetails): Promise<void>
```

Show a notification through the Web Notification API; skipped when refused, absent or obsolete by then.

<a id="interface-pickFilesThroughInput"></a>

**`pickFilesThroughInput`** · `src/frontend/lib/platform/browser.ts:41-51` · function · ×1 files · ×1 uses

```ts
export function pickFilesThroughInput(options?: { multiple?: boolean; accept?: string }): Promise<File[]>
```

Open the file chooser and resolve with the chosen files, none when cancelled.
