# `src/frontend/lib/backend/api/system.ts`

Backend config, provider usage, OCR stream, dictation and redeploy routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/sse.ts`](../sse.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createOCRStream`](#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:21-26` |
| [`fetchBackendConfig`](#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/system.ts:12-14` |
| [`fetchProviderUsage`](#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` skips the server's 5 minute cache. | `src/frontend/lib/backend/api/system.ts:8-10` |
| [`saveAnimatedBackground`](#interface-saveAnimatedBackground) | function | ×1 | ×1 | Store whether the animated app background shows, for this user. | `src/frontend/lib/backend/api/system.ts:17-19` |
| [`startRedeploy`](#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/backend/api/system.ts:34-36` |
| [`transcribeDictation`](#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/backend/api/system.ts:29-31` |

<a id="interface-createOCRStream"></a>

**`createOCRStream`** · `src/frontend/lib/backend/api/system.ts:21-26` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/backend/api/system.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig>
```

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/backend/api/system.ts:8-10` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` skips the server's 5 minute cache.

<a id="interface-saveAnimatedBackground"></a>

**`saveAnimatedBackground`** · `src/frontend/lib/backend/api/system.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function saveAnimatedBackground(enabled: boolean): Promise<void>
```

Store whether the animated app background shows, for this user.

<a id="interface-startRedeploy"></a>

**`startRedeploy`** · `src/frontend/lib/backend/api/system.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

<a id="interface-transcribeDictation"></a>

**`transcribeDictation`** · `src/frontend/lib/backend/api/system.ts:29-31` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.
