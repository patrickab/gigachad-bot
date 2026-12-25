# `packages/completion-bridge/src/pi/runtime.ts`

Loads Pi's model runtime for the adapter and reloads it when Pi's model files change on disk.

The adapter shares Pi's model registry and logins with the Pi sessions running on the machine. Loading them once would miss models that are added later, so each call compares the model files with their last seen state and reloads when they changed; no restart is needed.

Consumes:
- Pi's agent directory (`PI_CODING_AGENT_DIR`, default `~/.pi/agent`): `auth.json`, `models.json` and `models-store.json`

Provides:
- A function that returns the current model collection on every call
- A `models.json` that becomes malformed after a load leaves the loaded models in place, with a warning in the log

Invariants:
- The model catalogue store is never written and never refreshed over the network: Pi itself keeps it current
- `auth.json` is the only file written, on a token refresh under Pi's own file lock, so no Pi session loses a rotated token
- The files' state is taken before the load, so that a change during it triggers a reload on the next call
- The warning about a malformed file leaves out Pi's error text, which can quote the file and its API keys

State:
- One runtime, its file stamp and the running reload, in memory per created function

Facts:
- Pi reads a malformed `models.json` as an empty one without throwing, so a second runtime probes the file before each reload
- While `models.json` is malformed, changes of the catalogue store are not loaded either
- A `models.json` malformed at the first load still leaves only the built-in models, without a warning
- The probe reads Pi's private `config`, since the public error also reports a single unusable provider, which Pi skips by itself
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
| [`reloadingPiRuntime`](#interface-reloadingPiRuntime) | function | ×1 | ×1 | Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last… | `packages/completion-bridge/src/pi/runtime.ts:68-95` |
| [`renewLogin`](#interface-renewLogin) | function | ×1 | ×0 | Renews `provider`'s OAuth login under Pi's file lock unless it stays valid for `minValidityMs`; does nothing without… | `packages/completion-bridge/src/pi/runtime.ts:98-101` |

<a id="interface-reloadingPiRuntime"></a>

**`reloadingPiRuntime`** · `packages/completion-bridge/src/pi/runtime.ts:68-95` · function · ×1 files · ×1 uses

```ts
export function reloadingPiRuntime(): () => Promise<Models>
```

Pi's runtime, created on first use (a failed start retries), reloading when either model file changed since the last call.

<a id="interface-renewLogin"></a>

**`renewLogin`** · `packages/completion-bridge/src/pi/runtime.ts:98-101` · function · ×1 files · ×0 uses

```ts
export async function renewLogin(provider: string, minValidityMs: number): Promise<void>
```

Renews `provider`'s OAuth login under Pi's file lock unless it stays valid for `minValidityMs`; does nothing without one.
