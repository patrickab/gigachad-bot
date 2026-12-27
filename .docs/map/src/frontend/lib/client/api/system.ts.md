# `src/frontend/lib/client/api/system.ts`

Backend calls for app config, user settings, provider usage, text recognition, dictation and redeploy.

Consumes:
- The backend's config, settings, provider-usage, OCR, dictation and redeploy routes

Provides:
- A check whether the backend answers right now, which never rejects

Facts:
- The reachability check asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend
- A 4xx counts as reachable, a 5xx does not: it means a proxy without a backend or a backend without its database
- Provider usage is cached 60 s by genai-host unless a refresh is asked for
- Setting a value to null resets it to its default; unset ones are absent from the answer
- Dictation expects a 16 kHz mono WAV and answers empty text for silence
- A redeploy restarts the backend shortly after the call returns and is open only to host-access logins

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/http/sse.ts`](../http/sse.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HostChoice`](#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:87` |
| [`MachineStatus`](#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:86` |
| [`UserSettingsData`](#interface-UserSettingsData) | type | ×2 | ×23 |  | `src/frontend/lib/client/api/system.ts:51` |
| [`fetchHosts`](#interface-fetchHosts) | function | ×2 | ×2 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:93-95` |
| [`hostKey`](#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:90` |
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:13` |
| [`Machine`](#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:85` |
| [`createOCRStream`](#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:63-68` |
| [`fetchBackendConfig`](#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:30-32` |
| [`fetchClaudeAccounts`](#interface-fetchClaudeAccounts) | function | ×1 | ×1 | The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below. | `src/frontend/lib/client/api/system.ts:16-18` |
| [`fetchMachineStatuses`](#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:108-110` |
| [`fetchMachines`](#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:98-100` |
| [`fetchProviderUsage`](#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. | `src/frontend/lib/client/api/system.ts:9-11` |
| [`fetchUserSettings`](#interface-fetchUserSettings) | function | ×1 | ×1 | The signed-in user's settings; unset ones are absent. | `src/frontend/lib/client/api/system.ts:54-56` |
| [`isBackendReachable`](#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend answers requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:42-49` |
| [`removeClaudeAccount`](#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:26-28` |
| [`saveMachines`](#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:103-105` |
| [`startRedeploy`](#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:81-83` |
| [`switchClaudeAccount`](#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:21-23` |
| [`transcribeDictation`](#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:74-78` |
| [`updateUserSettings`](#interface-updateUserSettings) | function | ×1 | ×2 | Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for… | `src/frontend/lib/client/api/system.ts:59-61` |

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:87` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:86` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

<a id="interface-UserSettingsData"></a>

**`UserSettingsData`** · `src/frontend/lib/client/api/system.ts:51` · type · ×2 files · ×23 uses

```ts
export type UserSettingsData
```

<a id="interface-fetchHosts"></a>

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:93-95` · function · ×2 files · ×2 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

<a id="interface-hostKey"></a>

**`hostKey`** · `src/frontend/lib/client/api/system.ts:90` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:13` · type · ×1 files · ×1 uses

```ts
export type ClaudeAccounts
```

<a id="interface-Machine"></a>

**`Machine`** · `src/frontend/lib/client/api/system.ts:85` · type · ×1 files · ×12 uses

```ts
export type Machine
```

<a id="interface-createOCRStream"></a>

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:63-68` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/client/api/system.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig>
```

<a id="interface-fetchClaudeAccounts"></a>

**`fetchClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:16-18` · function · ×1 files · ×1 uses

```ts
export async function fetchClaudeAccounts(signal?: AbortSignal): Promise<ClaudeAccounts>
```

The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below.

<a id="interface-fetchMachineStatuses"></a>

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:108-110` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(signal?: AbortSignal): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

<a id="interface-fetchMachines"></a>

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:98-100` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(signal?: AbortSignal): Promise<Machine[]>
```

The machines whose compute agents may use.

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/client/api/system.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` skips the server's 5 minute cache.

<a id="interface-fetchUserSettings"></a>

**`fetchUserSettings`** · `src/frontend/lib/client/api/system.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function fetchUserSettings(signal?: AbortSignal): Promise<UserSettingsData>
```

The signed-in user's settings; unset ones are absent.

<a id="interface-isBackendReachable"></a>

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:42-49` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend answers requests right now; never rejects.

Asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend. A 4xx is still
an answer, a 5xx is a proxy without a backend or a backend without its database.

<a id="interface-removeClaudeAccount"></a>

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

<a id="interface-saveMachines"></a>

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:103-105` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

<a id="interface-startRedeploy"></a>

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:81-83` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

<a id="interface-switchClaudeAccount"></a>

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

<a id="interface-transcribeDictation"></a>

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:74-78` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

<a id="interface-updateUserSettings"></a>

**`updateUserSettings`** · `src/frontend/lib/client/api/system.ts:59-61` · function · ×1 files · ×2 uses

```ts
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData>
```

Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for changes stored as it closes.
