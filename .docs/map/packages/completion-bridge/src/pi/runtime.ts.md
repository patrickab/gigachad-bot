# `packages/completion-bridge/src/pi/runtime.ts`

Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk.

The adapter shares Pi's model registry and logins with the Pi sessions running on the machine. Loading them once would miss models that are added later, so each call compares the model files with their last seen state and reloads when they changed; no restart is needed.

Consumes:
- Pi's agent directory (`PI_CODING_AGENT_DIR`, default `~/.pi/agent`): `auth.json`, `models.json` and `models-store.json`

Provides:
- A function that returns the current model collection on every call

Invariants:
- The model catalogue store is never written and never refreshed over the network: Pi itself keeps it current
- `auth.json` is the only file written, on a token refresh under Pi's own file lock, so no Pi session loses a rotated token
- The files' state is taken before the load, so that a change during it triggers a reload on the next call

State:
- One runtime, its file stamp and the running reload, in memory per created function

Facts:
- A failed start or reload rejects the call and is tried again by the next one
- The stamp includes the inode, because a sync replaces a file by an atomic rename
- An unreadable catalogue store counts as absent: Pi may be writing it, and the built-in catalogue still applies

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reloadingPiRuntime`](#interface-reloadingPiRuntime) | function | ×1 | ×1 | Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last… | `packages/completion-bridge/src/pi/runtime.ts:54-81` |

<a id="interface-reloadingPiRuntime"></a>

**`reloadingPiRuntime`** · `packages/completion-bridge/src/pi/runtime.ts:54-81` · function · ×1 files · ×1 uses

```ts
export function reloadingPiRuntime(): () => Promise<Models>
```

Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last call.
