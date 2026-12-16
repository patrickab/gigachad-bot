# `pi-host/src/host/local/watch.ts`

Sessions-directory watcher (M25): reports session files written by anyone, the Pi TUI included, so lists update live,…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/local/paths.ts`](paths.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchSessions`](#interface-watchSessions) | function | ×1 | ×1 | Watch the live session root, the factory's data root and the memory-store root until the returned function is called. | `pi-host/src/host/local/watch.ts:37-63` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `pi-host/src/host/local/watch.ts:20` |

<a id="interface-watchSessions"></a>

**`watchSessions`** · `pi-host/src/host/local/watch.ts:37-63` · function · ×1 files · ×1 uses

```ts
export function watchSessions(onChange: (sessionPaths: string[]) => void): () => void
```

Watch the live session root, the factory's data root and the memory-store root until the returned function is called.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `pi-host/src/host/local/watch.ts:20` · constant · ×0 files · ×0 uses

```ts
export const DEBOUNCE_MS
```
