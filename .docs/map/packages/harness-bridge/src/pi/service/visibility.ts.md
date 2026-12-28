# `packages/harness-bridge/src/pi/service/visibility.ts`

Sets a session's visibility, and creates, forks and lists sessions with one.

Facts:
- These are methods of their own so that an older service rejects them `outdated` instead of ignoring the visibility and showing the session
- A hidden session is marked before its file exists, so no listing or event shows it as listed

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/visibility.ts:19` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/visibility.ts:19` · unknown · ×1 files · ×1 uses
