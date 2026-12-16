# `pi-host/src/sidecar.ts`

Private session state, pin and profile marker (M19, M20, C6, G5) over a Host's sidecar operations.

## Directory

- [`pi-host/src/`](../src.md)

## Imports

- [`pi-host/src/host/index.ts`](host/index.ts.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](catalog/index.ts.md)
- [`pi-host/src/supervisor/host.ts`](supervisor/host.ts.md)
- [`pi-host/src/supervisor/index.ts`](supervisor/index.ts.md)
- [`pi-host/src/supervisor/spares.ts`](supervisor/spares.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`profileOf`](#interface-profileOf) | function | ×2 | ×3 | The profile a session was started with (G5), `coding` without a marker. | `pi-host/src/sidecar.ts:40-42` |
| [`copyPrivateState`](#interface-copyPrivateState) | function | ×1 | ×1 | Copy private data and the profile marker to a forked session; the fork starts unpinned at revision 0. | `pi-host/src/sidecar.ts:33-37` |
| [`isPinned`](#interface-isPinned) | function | ×1 | ×1 | True when the session's private state pins it (M20). | `pi-host/src/sidecar.ts:28-30` |
| [`markSpawn`](#interface-markSpawn) | function | ×1 | ×1 | Record the profile and the `PI_CACHE_RETENTION` a session's Pi started with. A `coding` session with Pi's default… | `pi-host/src/sidecar.ts:48-55` |
| [`updateState`](#interface-updateState) | function | ×1 | ×1 | Read-modify-write the state, serialized per session so concurrent requests cannot lose updates. | `pi-host/src/sidecar.ts:12-25` |

<a id="interface-profileOf"></a>

**`profileOf`** · `pi-host/src/sidecar.ts:40-42` · function · ×2 files · ×3 uses

```ts
export async function profileOf(host: Host, sessionPath: string): Promise<Profile>
```

The profile a session was started with (G5), `coding` without a marker.

<a id="interface-copyPrivateState"></a>

**`copyPrivateState`** · `pi-host/src/sidecar.ts:33-37` · function · ×1 files · ×1 uses

```ts
export async function copyPrivateState(host: Host, fromPath: string, toPath: string): Promise<void>
```

Copy private data and the profile marker to a forked session; the fork starts unpinned at revision 0.

<a id="interface-isPinned"></a>

**`isPinned`** · `pi-host/src/sidecar.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function isPinned(host: Host, sessionPath: string): Promise<boolean>
```

True when the session's private state pins it (M20).

<a id="interface-markSpawn"></a>

**`markSpawn`** · `pi-host/src/sidecar.ts:48-55` · function · ×1 files · ×1 uses

```ts
export async function markSpawn(host: Host, sessionPath: string, profile: Profile, retention: string | undefined): Promise<void>
```

Record the profile and the `PI_CACHE_RETENTION` a session's Pi started with. A `coding` session with Pi's default
retention (`short`, or unset) gets no sidecar.

<a id="interface-updateState"></a>

**`updateState`** · `pi-host/src/sidecar.ts:12-25` · function · ×1 files · ×1 uses

```ts
export async function updateState(host: Host, sessionPath: string, update: (state: PrivateState) => PrivateState | undefined): Promise<void>
```

Read-modify-write the state, serialized per session so concurrent requests cannot lose updates.
