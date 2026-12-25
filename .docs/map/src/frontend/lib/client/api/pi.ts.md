# `src/frontend/lib/client/api/pi.ts`

Backend calls that support the agent composer: repositories, file completion, pasted videos and Pi packages.

Consumes:
- Backend routes under `/api/pi`

Provides:
- The folders an agent session can start in: those directly under `~/git` and `~/dev`, and Git checkouts elsewhere under `~`
- File paths for `@` mentions, and a stored video's path to mention
- The packages installed in the user's Pi settings

Invariants:
- Completion and pastes share one scope: one of these repositories by name, or an absolute folder

Facts:
- At most 500 files come back and they are unranked; the UI ranks them
- The header names genai-host settings, but no such call exists in this file
- A pasted video is sent through a body serializer over a placeholder, since the schema types the multipart body as plain fields

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRepository`](#interface-PiRepository) | type | ×5 | ×17 |  | `src/frontend/lib/client/api/pi.ts:8` |
| [`PiFileScope`](#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/client/api/pi.ts:11` |
| [`fetchPiRepositories`](#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:16-18` |
| [`fetchPiFiles`](#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/client/api/pi.ts:21-25` |
| [`fetchPiPackages`](#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:38-40` |
| [`pastePiVideo`](#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/client/api/pi.ts:28-33` |
| [`PiInstalledPackage`](#interface-PiInstalledPackage) | type | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/frontend/lib/client/api/pi.ts:36` |

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:8` · type · ×5 files · ×17 uses

```ts
export type PiRepository
```

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:16-18` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:21-25` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:28-33` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

<a id="interface-PiInstalledPackage"></a>

**`PiInstalledPackage`** · `src/frontend/lib/client/api/pi.ts:36` · type · ×0 files · ×0 uses

```ts
export type PiInstalledPackage
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.
