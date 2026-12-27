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
| [`HostChoice`](#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:107` |
| [`MachineStatus`](#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:106` |
| [`UserSettingsData`](#interface-UserSettingsData) | type | ×2 | ×23 |  | `src/frontend/lib/client/api/system.ts:71` |
| [`fetchHosts`](#interface-fetchHosts) | function | ×2 | ×2 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:113-115` |
| [`hostKey`](#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:110` |
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:13` |
| [`Machine`](#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:105` |
| [`UsageReset`](#interface-UsageReset) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/system.ts:20` |
| [`createOCRStream`](#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:83-88` |
| [`fetchBackendConfig`](#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:50-52` |
| [`fetchClaudeAccounts`](#interface-fetchClaudeAccounts) | function | ×1 | ×1 | The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only, like the calls below. | `src/frontend/lib/client/api/system.ts:16-18` |
| [`fetchMachineStatuses`](#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:128-130` |
| [`fetchMachines`](#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:118-120` |
| [`fetchPreviewModels`](#interface-fetchPreviewModels) | function | ×1 | ×1 | What this preview's model calls run on, as gateway ids; null outside a preview. | `src/frontend/lib/client/api/system.ts:41-43` |
| [`fetchProviderUsage`](#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. | `src/frontend/lib/client/api/system.ts:9-11` |
| [`fetchUserSettings`](#interface-fetchUserSettings) | function | ×1 | ×1 | The signed-in user's settings; unset ones are absent. | `src/frontend/lib/client/api/system.ts:74-76` |
| [`isBackendReachable`](#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend answers requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:62-69` |
| [`pickPreviewModel`](#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:46-48` |
| [`removeClaudeAccount`](#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:34-36` |
| [`resetProviderUsage`](#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:23-26` |
| [`saveMachines`](#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:123-125` |
| [`startRedeploy`](#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:101-103` |
| [`switchClaudeAccount`](#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:29-31` |
| [`transcribeDictation`](#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:94-98` |
| [`updateUserSettings`](#interface-updateUserSettings) | function | ×1 | ×2 | Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for… | `src/frontend/lib/client/api/system.ts:79-81` |
| [`PreviewModels`](#interface-PreviewModels) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/system.ts:38` |

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:107` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:106` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

<a id="interface-UserSettingsData"></a>

**`UserSettingsData`** · `src/frontend/lib/client/api/system.ts:71` · type · ×2 files · ×23 uses

```ts
export type UserSettingsData
```

<a id="interface-fetchHosts"></a>

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:113-115` · function · ×2 files · ×2 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

<a id="interface-hostKey"></a>

**`hostKey`** · `src/frontend/lib/client/api/system.ts:110` · constant · ×2 files · ×5 uses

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

**`Machine`** · `src/frontend/lib/client/api/system.ts:105` · type · ×1 files · ×12 uses

```ts
export type Machine
```

<a id="interface-UsageReset"></a>

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:20` · type · ×1 files · ×3 uses

```ts
export type UsageReset
```

<a id="interface-createOCRStream"></a>

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:83-88` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/client/api/system.ts:50-52` · function · ×1 files · ×1 uses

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

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:128-130` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(signal?: AbortSignal): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

<a id="interface-fetchMachines"></a>

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:118-120` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(signal?: AbortSignal): Promise<Machine[]>
```

The machines whose compute agents may use.

<a id="interface-fetchPreviewModels"></a>

**`fetchPreviewModels`** · `src/frontend/lib/client/api/system.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPreviewModels(signal?: AbortSignal): Promise<PreviewModels | null>
```

What this preview's model calls run on, as gateway ids; null outside a preview.

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/client/api/system.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` skips the server's 5 minute cache.

<a id="interface-fetchUserSettings"></a>

**`fetchUserSettings`** · `src/frontend/lib/client/api/system.ts:74-76` · function · ×1 files · ×1 uses

```ts
export async function fetchUserSettings(signal?: AbortSignal): Promise<UserSettingsData>
```

The signed-in user's settings; unset ones are absent.

<a id="interface-isBackendReachable"></a>

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:62-69` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend answers requests right now; never rejects.

Asks an `/api` route, not `/healthz`: the dev stack over the tailnet routes only `/api` to the backend. A 4xx is still
an answer, a 5xx is a proxy without a backend or a backend without its database.

<a id="interface-pickPreviewModel"></a>

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

<a id="interface-removeClaudeAccount"></a>

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

<a id="interface-resetProviderUsage"></a>

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:23-26` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

<a id="interface-saveMachines"></a>

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:123-125` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

<a id="interface-startRedeploy"></a>

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:101-103` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

<a id="interface-switchClaudeAccount"></a>

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

<a id="interface-transcribeDictation"></a>

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:94-98` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

<a id="interface-updateUserSettings"></a>

**`updateUserSettings`** · `src/frontend/lib/client/api/system.ts:79-81` · function · ×1 files · ×2 uses

```ts
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData>
```

Change the named settings; `null` resets one to its default. Returns the stored settings. Outlives the page, for changes stored as it closes.

<a id="interface-PreviewModels"></a>

**`PreviewModels`** · `src/frontend/lib/client/api/system.ts:38` · type · ×0 files · ×0 uses

```ts
export type PreviewModels
```
