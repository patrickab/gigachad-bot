# `src/frontend/lib/client/api/pi.ts`

Backend calls that support the agent composer: repositories, agents, file completion, pasted videos and Pi packages.

Consumes:
- Backend routes under `/api/pi`

Provides:
- The folders an agent session can start in: those directly under `~/git` and `~/dev`, and Git checkouts elsewhere under `~`
- The agents a new thread can start with, the user's own first
- File paths for `@` mentions, and a stored video's path to mention
- The packages installed in the user's Pi settings

Invariants:
- Completion and pastes share one scope: one of these repositories by name, or an absolute folder

Facts:
- At most 500 files come back and they are unranked; the UI ranks them
- A pasted video is sent through a body serializer over a placeholder, since the schema types the file part as a string

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiRepository`](#interface-PiRepository) | type | ×6 | ×21 |  | `src/frontend/lib/client/api/pi.ts:8` |
| [`PiFileScope`](#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder. | `src/frontend/lib/client/api/pi.ts:11` |
| [`fetchPiRepositories`](#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:16-18` |
| [`fetchAgents`](#interface-fetchAgents) | function | ×1 | ×1 | The agents a new thread can start with, the user's own first. | `src/frontend/lib/client/api/pi.ts:21-23` |
| [`fetchPiFiles`](#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked. | `src/frontend/lib/client/api/pi.ts:26-30` |
| [`fetchPiPackages`](#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:43-45` |
| [`pastePiVideo`](#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/client/api/pi.ts:33-38` |
| [`PiInstalledPackage`](#interface-PiInstalledPackage) | type | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/frontend/lib/client/api/pi.ts:41` |

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:8` · type · ×6 files · ×21 uses

```ts
export type PiRepository
```

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder.

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:16-18` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

<a id="interface-fetchAgents"></a>

**`fetchAgents`** · `src/frontend/lib/client/api/pi.ts:21-23` · function · ×1 files · ×1 uses

```ts
export function fetchAgents(signal?: AbortSignal): Promise<AgentChoice[]>
```

The agents a new thread can start with, the user's own first.

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:26-30` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked.

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:33-38` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

<a id="interface-PiInstalledPackage"></a>

**`PiInstalledPackage`** · `src/frontend/lib/client/api/pi.ts:41` · type · ×0 files · ×0 uses

```ts
export type PiInstalledPackage
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.
