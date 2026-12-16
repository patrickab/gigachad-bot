# `pi-host/src/host/local/state.ts`

Private state sidecar files `<session>.jsonl.gigachad.json` on this machine (M19, M20, C6).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/json.ts`](../../json.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)
- [`pi-host/src/host/local/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`moveSidecar`](#interface-moveSidecar) | function | ×1 | ×1 | Move the sidecar along with its session file, no-op when none exists. | `pi-host/src/host/local/state.ts:61-70` |
| [`readState`](#interface-readState) | function | ×1 | ×1 | A session's private state, defaults when no sidecar exists or it is not JSON. Other read errors (EMFILE, EIO, EACCES)… | `pi-host/src/host/local/state.ts:21-44` |
| [`removeSidecar`](#interface-removeSidecar) | function | ×1 | ×1 | Remove the sidecar of a deleted session file, no-op when none exists. | `pi-host/src/host/local/state.ts:73-75` |
| [`writeState`](#interface-writeState) | function | ×1 | ×1 | Write the sidecar through a temp file and rename so readers never see a partial file. | `pi-host/src/host/local/state.ts:47-58` |

<a id="interface-moveSidecar"></a>

**`moveSidecar`** · `pi-host/src/host/local/state.ts:61-70` · function · ×1 files · ×1 uses

```ts
export async function moveSidecar(fromPath: string, toPath: string): Promise<void>
```

Move the sidecar along with its session file, no-op when none exists.

<a id="interface-readState"></a>

**`readState`** · `pi-host/src/host/local/state.ts:21-44` · function · ×1 files · ×1 uses

```ts
export async function readState(sessionPath: string): Promise<PrivateState>
```

A session's private state, defaults when no sidecar exists or it is not JSON. Other read errors (EMFILE, EIO,
EACCES) throw: a default would unpin the session for eviction and be written back over the sidecar.

<a id="interface-removeSidecar"></a>

**`removeSidecar`** · `pi-host/src/host/local/state.ts:73-75` · function · ×1 files · ×1 uses

```ts
export async function removeSidecar(sessionPath: string): Promise<void>
```

Remove the sidecar of a deleted session file, no-op when none exists.

<a id="interface-writeState"></a>

**`writeState`** · `pi-host/src/host/local/state.ts:47-58` · function · ×1 files · ×1 uses

```ts
export async function writeState(sessionPath: string, state: PrivateState): Promise<void>
```

Write the sidecar through a temp file and rename so readers never see a partial file.
