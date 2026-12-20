# `src/frontend/lib/backend/api/pi.ts`

Pi agent routes: repositories, `@` completion, pasted videos, Pi packages and pi-host settings (`backend/routes/pi.py`).

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRepository`](#interface-PiRepository) | interface | ×4 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`PiFileScope`](#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:11` |
| [`fetchPiFiles`](#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:19-23` |
| [`fetchPiPackages`](#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:37-39` |
| [`fetchPiRepositories`](#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:14-16` |
| [`pastePiVideo`](#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:26-29` |
| [`PiInstalledPackage`](#interface-PiInstalledPackage) | interface | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/frontend/lib/backend/api/pi.ts:32-35` |

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×4 files · ×13 uses

```ts
export interface PiRepository
```

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:19-23` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:26-29` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

<a id="interface-PiInstalledPackage"></a>

**`PiInstalledPackage`** · `src/frontend/lib/backend/api/pi.ts:32-35` · interface · ×0 files · ×0 uses

```ts
export interface PiInstalledPackage
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.
